import os
import asyncio
import time
import json
import logging
import re
from typing import Dict, Any, List, Union, Optional, Tuple, Type
from abc import ABC, abstractmethod
from PIL import Image
from openai import AsyncOpenAI, APIError, Timeout, RateLimitError
from dotenv import load_dotenv
import torch
from torchvision import models, transforms
from torch.nn import functional as F
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, GenerationConfig
import mmdet
from mmdet.apis import init_detector, inference_detector
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type, before_sleep_log

# 加载环境变量
load_dotenv()

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# 确保mmdet模型配置（图表区域检测备用）
try:
    MMDET_CONFIG = os.getenv("MMDET_CONFIG", "configs/faster_rcnn/faster_rcnn_r50_fpn_1x_coco.py")
    MMDET_CHECKPOINT = os.getenv("MMDET_CHECKPOINT", "checkpoints/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth")
    mmdet_model = init_detector(MMDET_CONFIG, MMDET_CHECKPOINT, device='cuda:0' if torch.cuda.is_available() else 'cpu')
    MMDET_AVAILABLE = True
except Exception as e:
    logging.warning(f"mmdet初始化失败，图表区域检测功能将禁用: {str(e)}")
    MMDET_AVAILABLE = False

# 文本提取与VLM分析工具依赖
from .prompts import get_image_analysis_prompt
from .image_analysis_utils import (
    QwenVLAnalyzer,  # 导入Qwen VLM分析器
    extract_json_content,
    image_to_base64_async,
    extract_text_from_pdf
)


# ===================== 监控指标管理（保持原有功能） =====================
class MonitoringMetrics:
    """监控指标管理器：API调用、检索、缓存核心指标"""

    def __init__(self):
        # API调用指标（新增VLM调用统计维度）
        self.api_total_calls = 0
        self.api_failed_calls = 0
        self.vlm_total_calls = 0  # VLM专属调用次数
        self.vlm_failed_calls = 0  # VLM专属失败次数
        self.vlm_verification_count = 0  # VLM验证调用次数
        self.vlm_fix_count = 0  # VLM修正调用次数

        # 检索指标
        self.retrieval_total_queries = 0
        self.retrieval_hits = 0

        # 缓存指标
        self.cache_total_requests = 0
        self.cache_hits = 0

    @property
    def api_failure_rate(self) -> float:
        return self.api_failed_calls / self.api_total_calls if self.api_total_calls > 0 else 0.0

    @property
    def vlm_failure_rate(self) -> float:
        return self.vlm_failed_calls / self.vlm_total_calls if self.vlm_total_calls > 0 else 0.0

    @property
    def retrieval_hit_rate(self) -> float:
        return self.retrieval_hits / self.retrieval_total_queries if self.retrieval_total_queries > 0 else 0.0

    @property
    def cache_usage_rate(self) -> float:
        return self.cache_hits / self.cache_total_requests if self.cache_total_requests > 0 else 0.0

    def reset_metrics(self) -> None:
        self.api_total_calls = 0
        self.api_failed_calls = 0
        self.vlm_total_calls = 0
        self.vlm_failed_calls = 0
        self.vlm_verification_count = 0
        self.vlm_fix_count = 0
        self.retrieval_total_queries = 0
        self.retrieval_hits = 0
        self.cache_total_requests = 0
        self.cache_hits = 0

    def __str__(self) -> str:
        return (f"API失败率: {self.api_failure_rate:.2%}, "
                f"VLM失败率: {self.vlm_failure_rate:.2%}, "
                f"检索命中率: {self.retrieval_hit_rate:.2%}, "
                f"缓存使用率: {self.cache_usage_rate:.2%}")


# ===================== 抽象基类定义（统一多模态分析接口） =====================
class BaseMultiModalAnalyzer(ABC):
    """多模态分析器抽象基类：统一图像、文本等分析接口"""

    def __init__(self):
        self.metrics = MonitoringMetrics()

    @abstractmethod
    async def analyze_image(
            self,
            image_url: str = None,
            local_image_path: str = None,
            model: str = None,
            detail: str = "low",
            prompt: str = None,
            temperature: float = 0.1,
            text_context: Optional[str] = None,
            pdf_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """分析图像并返回结构化描述（含路径+文本描述，支持检索）"""
        pass

    async def close(self):
        """关闭资源（如模型连接、客户端）"""
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()


# 辅助函数：提取文本中的数值信息
def extract_numbers(text: str) -> set:
    """提取文本中的数值（包括整数、小数、百分比）"""
    # 匹配整数、小数和百分比
    pattern = r'-?\d+\.?\d*%?'
    return set(re.findall(pattern, text))


# ===================== 核心修复：Qwen VLM图像分析实现 =====================
class AsyncImageAnalysis(BaseMultiModalAnalyzer):
    """补全VLM调用逻辑：基于Qwen-VL实现财报图表结构化分析"""

    def __init__(self, provider: str = "zhipu", vlm_model: str = "qwen-vl-max"):
        super().__init__()
        # 初始化Qwen VLM分析器（支持多provider扩展）
        self.analyzer = QwenVLAnalyzer(provider=provider)
        self.vlm_model = vlm_model  # 记录使用的VLM模型
        logger.info(f"✅ Qwen VLM分析器初始化完成（provider: {provider}, model: {vlm_model}）")

    @retry(
        stop=stop_after_attempt(3),  # 3次重试
        wait=wait_exponential(multiplier=1, min=2, max=10),  # 指数退避等待
        retry=retry_if_exception_type((APIError, Timeout, ConnectionError, RateLimitError)),
        before_sleep=before_sleep_log(logger, logging.WARNING)
    )
    async def analyze_image(
            self,
            local_image_path: str,  # 强制要求本地路径（pipeline衔接核心参数）
            text_context: Optional[str] = None,  # 可选：关联文本上下文（如财报章节标题）
            prompt: Optional[str] = None,
            temperature: float = 0.1,
            verification_threshold: float = 0.7  # 验证阈值：70%重叠度
    ) -> Dict[str, Any]:
        """
        核心功能：调用VLM生成图像结构化描述，支持交叉验证提升准确性
        返回结构：包含图像路径+描述文本+关键信息+验证结果，确保可被文本检索/生成模块利用
        """
        # 1. 校验输入（确保图像路径有效）
        if not local_image_path or not os.path.exists(local_image_path):
            self.metrics.vlm_failed_calls += 1
            raise ValueError(f"无效图像路径：{local_image_path}（文件不存在或路径为空）")

        # 2. 构造财报图表专用Prompt（默认覆盖，支持自定义）
        default_prompt = (
            "请详细分析该财报图表，输出以下结构化信息："
            "1. 图表类型（柱状图/折线图/饼图/其他）；"
            "2. 坐标轴说明（X轴：时间/类别，Y轴：指标名称/单位）；"
            "3. 数据趋势（如：Q1-Q4营收持续增长/Q2利润环比下降15%）；"
            "4. 关键数值（最大值/最小值对应的季度/类别及具体数值）；"
            "5. 核心结论（如：北美市场为主要收入来源，占比62%）。"
            f"{'结合上下文：' + text_context if text_context else ''}"
        )
        final_prompt = prompt or default_prompt

        # 3. 调用VLM生成原始描述
        self.metrics.vlm_total_calls += 1
        try:
            # 生成原始描述
            original_response = await self.analyzer.async_analyze(
                image_path=local_image_path,
                prompt=final_prompt,
                temperature=temperature,
                model=self.vlm_model
            )

            # 4. 交叉验证：生成验证描述
            self.metrics.vlm_verification_count += 1
            verify_prompt = (
                f"请用另一种方式描述图片中的核心数据（如数值、趋势），忽略冗余信息。"
                f"重点关注与原始分析一致的关键数据点：{original_response}"
            )
            verify_response = await self.analyzer.async_analyze(
                image_path=local_image_path,
                prompt=verify_prompt,
                temperature=temperature,
                model=self.vlm_model
            )

            # 5. 提取关键数据并比对
            original_numbers = extract_numbers(original_response)
            verify_numbers = extract_numbers(verify_response)

            # 计算重叠度（处理空集情况）
            if not original_numbers:
                overlap_ratio = 0.0
            else:
                overlap = original_numbers & verify_numbers
                overlap_ratio = len(overlap) / len(original_numbers)

            # 6. 若验证不通过，进行第三次修正
            final_response = original_response
            verification_result = "passed"

            if overlap_ratio < verification_threshold:
                self.metrics.vlm_fix_count += 1
                verification_result = "fixed"
                fix_prompt = (
                    f"前两次描述数据不一致，请重新提取图片中的精确数值。"
                    f"第一次提取：{original_numbers}\n"
                    f"第二次提取：{verify_numbers}\n"
                    f"请以图片实际内容为准，提供准确的数值和趋势描述。"
                )
                final_response = await self.analyzer.async_analyze(
                    image_path=local_image_path,
                    prompt=fix_prompt,
                    temperature=0.0,  # 降低温度提高确定性
                    model=self.vlm_model
                )

            # 7. 提取结构化结果
            structured_desc = extract_json_content(final_response)
            if not structured_desc:
                structured_desc = {"raw_description": final_response}

            # 8. 构造最终返回结果
            result = {
                "image_path": local_image_path,
                "vlm_model_used": self.vlm_model,
                "description": final_response,
                "structured_info": structured_desc,
                "confidence": min(0.95, overlap_ratio + 0.1),  # 基于重叠度调整置信度
                "verification": {
                    "result": verification_result,
                    "overlap_ratio": round(overlap_ratio, 2),
                    "original_numbers": list(original_numbers),
                    "verify_numbers": list(verify_numbers)
                },
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            logger.info(
                f"✅ 图像分析完成：{os.path.basename(local_image_path)} "
                f"(验证结果: {verification_result}, 重叠度: {overlap_ratio:.2f})"
            )
            return result

        except Exception as e:
            self.metrics.vlm_failed_calls += 1
            logger.error(f"❌ VLM调用失败（图像：{local_image_path}）：{str(e)}")
            raise


# ===================== OpenAI兼容多模态分析器（保持原有功能） =====================
class OpenAIMultiModalAnalyzer(BaseMultiModalAnalyzer):
    """OpenAI DALL·E/GPT-4V兼容分析器，用于多模态扩展场景"""

    def __init__(
            self,
            api_key: str = None,
            base_url: str = None,
            default_model: str = "gpt-4-vision-preview"
    ):
        super().__init__()
        # 从环境变量加载密钥（优先于参数）
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.default_model = default_model

        if not self.api_key:
            raise ValueError("OpenAI API密钥未配置（需通过参数或OPENAI_API_KEY环境变量提供）")

        self.client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        logger.info(f"✅ OpenAI多模态分析器初始化完成（model: {self.default_model}）")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((APIError, Timeout, ConnectionError, RateLimitError)),
        before_sleep=before_sleep_log(logger, logging.WARNING)
    )
    async def analyze_image(
            self,
            image_url: str = None,
            local_image_path: str = None,
            model: str = None,
            detail: str = "low",
            prompt: str = None,
            temperature: float = 0.1,
            text_context: Optional[str] = None,
            pdf_path: Optional[str] = None
    ) -> Dict[str, Any]:
        self.metrics.api_total_calls += 1
        model = model or self.default_model
        prompt = prompt or get_image_analysis_prompt()

        # 处理图像输入（URL或本地路径转Base64）
        image_content = None
        if local_image_path:
            try:
                base64_img = await image_to_base64_async(local_image_path)
                image_content = f"data:image/jpeg;base64,{base64_img}"
            except Exception as e:
                self.metrics.api_failed_calls += 1
                raise ValueError(f"本地图像转换失败：{str(e)}") from e
        elif image_url:
            image_content = image_url
        else:
            self.metrics.api_failed_calls += 1
            raise ValueError("必须提供image_url或local_image_path")

        # 构建消息（支持上下文融合）
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_content, "detail": detail}}
                ]
            }
        ]
        if text_context:
            messages[0]["content"].insert(0, {"type": "text", "text": f"上下文：{text_context}"})

        # 调用OpenAI API
        try:
            response = await self.client.chat.completions.create(
                model=model, messages=messages, temperature=temperature, max_tokens=1024
            )
            result = extract_json_content(response.choices[0].message.content)
            return {
                **result,
                "model_used": model,
                "image_source": "url" if image_url else "local",
                "source_path": image_url or local_image_path
            }
        except Exception as e:
            self.metrics.api_failed_calls += 1
            logger.error(f"OpenAI API调用失败：{str(e)}")
            raise


# ===================== 图表类型校验工具（辅助VLM提升准确性） =====================
class ChartTypeClassifier:
    """基于ResNet-18的图表类型分类器，辅助VLM聚焦分析维度"""

    def __init__(self, model_weight_path: Optional[str] = None):
        self.classifier = None
        self.transform = None
        self.type_mapping = {
            0: "柱状图",
            1: "折线图",
            2: "饼图",
            3: "表格",
            4: "其他"
        }
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._initialize_model(model_weight_path)

    def _initialize_model(self, model_weight_path: Optional[str]) -> None:
        try:
            # 初始化微调后的ResNet-18（专注图表分类）
            self.classifier = models.resnet18(pretrained=False)
            num_ftrs = self.classifier.fc.in_features
            self.classifier.fc = torch.nn.Linear(num_ftrs, 5)  # 5类图表

            # 加载权重（优先使用用户提供路径，无则用随机初始化）
            if model_weight_path and os.path.exists(model_weight_path):
                self.classifier.load_state_dict(torch.load(model_weight_path, map_location=self.device))
                logger.info(f"✅ 图表分类器权重加载完成：{model_weight_path}")
            else:
                logging.warning("⚠️ 未提供有效权重路径，使用随机初始化模型（精度有限）")

            self.classifier.eval()
            self.classifier.to(self.device)

            # 图像预处理管道（适配ResNet输入）
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            logger.info("✅ 图表分类器初始化完成")

        except Exception as e:
            logging.error(f"❌ 图表分类器初始化失败：{str(e)}")
            self.classifier = None
            self.transform = None

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=3),
        retry=retry_if_exception_type((IOError, RuntimeError)),
        before_sleep=before_sleep_log(logger, logging.DEBUG)
    )
    def predict(self, image_path: str) -> Optional[str]:
        """预测图表类型，为VLM提供分析前置信息"""
        if not self.classifier or not self.transform:
            logger.warning("⚠️ 分类器未初始化，跳过图表类型预测")
            return None

        try:
            with Image.open(image_path).convert("RGB") as img:
                tensor = self.transform(img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    output = self.classifier(tensor)
                    pred_idx = F.softmax(output, dim=1).argmax().item()
                chart_type = self.type_mapping.get(pred_idx, "未知图表类型")
                logger.debug(f"📊 图表类型预测完成：{os.path.basename(image_path)} → {chart_type}")
                return chart_type
        except Exception as e:
            logger.error(f"❌ 图表类型预测失败（{image_path}）：{str(e)}")
            raise


# ===================== 审计日志与监控整合（增强VLM指标记录） =====================
class AuditLogManager:
    """审计日志管理器：整合多模态分析全链路指标与日志"""

    def __init__(self, metrics: Optional[MonitoringMetrics] = None):
        self.metrics = metrics or MonitoringMetrics()
        # Redis配置（优先环境变量，失败则用内存模拟）
        self._init_redis()

    def _init_redis(self):
        """初始化Redis连接（用于日志持久化）"""
        try:
            import redis
            self.redis_client = redis.Redis(
                host=os.getenv("REDIS_HOST", "localhost"),
                port=int(os.getenv("REDIS_PORT", 6379)),
                db=int(os.getenv("REDIS_DB", 0)),
                decode_responses=True,
                socket_timeout=5
            )
            self.redis_client.ping()  # 测试连接
            self.using_redis = True
            logger.info("✅ Redis审计日志存储初始化成功")
        except Exception as e:
            logger.warning(f"⚠️ Redis连接失败，使用内存模拟存储：{str(e)}")
            self.redis_client = {}  # 内存字典模拟
            self.using_redis = False

    def log_vlm_call(self, success: bool) -> None:
        """新增VLM调用日志记录"""
        self.metrics.vlm_total_calls += 1
        if not success:
            self.metrics.vlm_failed_calls += 1

    def log_api_call(self, success: bool) -> None:
        """原有API调用日志"""
        self.metrics.api_total_calls += 1
        if not success:
            self.metrics.api_failed_calls += 1

    def log_retrieval(self, hit: bool) -> None:
        """检索日志"""
        self.metrics.retrieval_total_queries += 1
        if hit:
            self.metrics.retrieval_hits += 1

    def log_cache(self, hit: bool) -> None:
        """缓存日志"""
        self.metrics.cache_total_requests += 1
        if hit:
            self.metrics.cache_hits += 1

    def export_metrics(self) -> Dict[str, float]:
        """导出指标（供Prometheus等监控系统采集）"""
        return {
            "api_failure_rate": self.metrics.api_failure_rate,
            "vlm_failure_rate": self.metrics.vlm_failure_rate,
            "retrieval_hit_rate": self.metrics.retrieval_hit_rate,
            "cache_usage_rate": self.metrics.cache_usage_rate,
            "api_total_calls": self.metrics.api_total_calls,
            "vlm_total_calls": self.metrics.vlm_total_calls,
            "vlm_verification_count": self.metrics.vlm_verification_count,
            "vlm_fix_count": self.metrics.vlm_fix_count,
            "retrieval_total_queries": self.metrics.retrieval_total_queries
        }

    def create_pre_log(self, question: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """创建分析前置日志（关联图像路径、请求参数等）"""
        log_id = os.urandom(16).hex()
        log_data = {
            "log_id": log_id,
            "question": question,
            "status": "processing",
            "timestamp": time.time(),
            "create_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metadata": metadata or {},
            "metrics_snapshot": self.export_metrics()  # 记录当前指标快照
        }
        # 存储日志（Redis或内存）
        if self.using_redis:
            self.redis_client.setex(f"audit_log:{log_id}", 3600 * 24, json.dumps(log_data, ensure_ascii=False))
        else:
            self.redis_client[f"audit_log:{log_id}"] = (log_data, time.time() + 3600 * 24)
        return log_id

    def update_log_result(self, log_id: str, result: Dict[str, Any], success: bool = True) -> None:
        """更新日志结果（关联VLM分析输出）"""
        log_key = f"audit_log:{log_id}"
        try:
            if self.using_redis:
                log_data = json.loads(self.redis_client.get(log_key) or "{}")
            else:
                log_data, _ = self.redis_client.get(log_key, ({}, 0))

            if not log_data:
                logger.warning(f"⚠️ 日志ID不存在：{log_id}")
                return

            # 更新日志内容
            log_data.update({
                "status": "success" if success else "failed",
                "finish_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "cost_time": round(time.time() - log_data["timestamp"], 2),
                "result": result if success else str(result)  # 失败时存储错误信息
            })

            # 重新存储
            if self.using_redis:
                self.redis_client.setex(log_key, 3600 * 24, json.dumps(log_data, ensure_ascii=False))
            else:
                self.redis_client[log_key] = (log_data, time.time() + 3600 * 24)
        except Exception as e:
            logger.error(f"❌ 更新日志失败（ID: {log_id}）：{str(e)}")