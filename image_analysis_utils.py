#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
图片分析工具类 - 基于LangChain ImageToText组件重构，支持结构化输出与业务解读
"""
import json
import os
import asyncio
from typing import Dict, Any, Optional, List, Tuple
from abc import ABC, abstractmethod
import aiofiles
import base64
import logging
from enum import Enum
from pydantic import BaseModel, Field  # 用于结构化输出定义

# LangChain核心依赖（新增）
try:
    from langchain_community.document_loaders.image import UnstructuredImageLoader
    from langchain_community.chat_models import ChatOpenAI, ChatZhipuAI
    from langchain_community.llms import HuggingFacePipeline
    from langchain.schema.messages import HumanMessage
    from langchain.output_parsers import PydanticOutputParser
    from langchain.prompts import PromptTemplate
    from langchain_community.llms import OpenAI

    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    logging.warning("未安装langchain相关库，结构化多模态分析功能将禁用")

# 多模态模型依赖
try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
    from PIL import Image

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("未安装transformers相关库，本地模型功能将禁用")

# 计算机视觉校验依赖
try:
    import mmdet
    from mmdet.apis import init_detector, inference_detector
    from mmcv.transforms import Compose

    MMDET_AVAILABLE = True
except ImportError:
    MMDET_AVAILABLE = False
    logging.warning("未安装mmdet，图表区域检测功能将禁用")

# API调用依赖
try:
    from openai import AsyncOpenAI
    from zhipuai import AsyncZhipuAI

    API_CLIENT_AVAILABLE = True
except ImportError:
    API_CLIENT_AVAILABLE = False
    logging.warning("未安装API客户端库，远程API功能将禁用")


# ===================== 1. 结构化输出定义（核心新增） =====================
class AxisInfo(BaseModel):
    """坐标轴信息模型"""
    x_axis: str = Field(description="X轴含义（如时间、产品类别、地区等）")
    y_axis: List[str] = Field(description="Y轴含义列表（支持多Y轴，如营收、增长率等）")
    unit: Dict[str, str] = Field(description="各轴单位映射（如{'x_axis': '季度', 'y_axis_0': '亿元'}）")


class KeyDataPoint(BaseModel):
    """关键数据点模型"""
    category: str = Field(description="数据类别（如Q1、华东地区、产品A等）")
    value: str = Field(description="数据值（含单位，如12.5亿元、8.2%等）")
    is_peak: bool = Field(description="是否为峰值数据（True/False）")


class StructuredImageAnalysisResult(BaseModel):
    """图片分析结构化输出模型（强制包含以下字段）"""
    chart_type: str = Field(description="图表类型（如柱状图、折线图、饼图、散点图等）")
    axis_info: AxisInfo = Field(description="坐标轴详细信息")
    key_data_points: List[KeyDataPoint] = Field(description="关键数据点列表（至少3个核心数据）")
    trend_conclusion: str = Field(description="数据趋势结论（如增长/下降/波动、增速变化等）")
    business_interpretation: str = Field(description="业务含义解读（结合行业常识分析原因，如市场扩张、季节因素等）")
    source: str = Field(description="分析来源（如本地Qwen-VL、智谱GLM-4V、OpenAI GPT-4o）")


# 初始化结构化输出解析器
parser = PydanticOutputParser(pydantic_object=StructuredImageAnalysisResult)
format_instructions = parser.get_format_instructions()

# 通用分析Prompt模板（融合结构化要求与业务解读）
ANALYSIS_PROMPT_TEMPLATE = """
你是专业的图表分析与业务解读专家，请严格按照以下要求分析图片：

1. 输出格式要求：
{format_instructions}

2. 分析内容要求：
- 图表类型：精准识别（柱状图/折线图/饼图/散点图/表格等）
- 坐标轴：明确X轴、Y轴含义及单位（支持多Y轴场景）
- 关键数据点：提取至少3个核心数据（含极值、转折点等），标注是否为峰值
- 趋势结论：基于数据描述整体趋势（如"2023Q1-Q4营收持续增长，Q3增速达峰值"）
- 业务解读：结合常见行业场景分析趋势原因（如"Q4营收增长源于海外市场扩张"、"Q2下滑受季节性需求影响"等）

3. 特殊处理：
- 若图片为非图表（如照片、纯文本），chart_type填"非图表"，其他字段按实际内容填充
- 数据模糊时需注明"数据未明确"，避免编造信息

图片相关上下文（如有）：{text_context}
"""


# ===================== 2. 配置与常量 =====================
class AnalyzerType(Enum):
    """分析器类型枚举（保持原有分类）"""
    LOCAL_QWEN_VL = "local_qwen_vl"
    ZHIPU = "zhipu"
    OPENAI = "openai"


DEFAULT_MODEL_PRIORITY = [
    AnalyzerType.LOCAL_QWEN_VL.value,
    AnalyzerType.ZHIPU.value,
    AnalyzerType.OPENAI.value
]

# 图表类型映射（与视觉模型输出对应，增强识别精度）
CHART_TYPE_MAPPING = {
    0: "柱状图",
    1: "折线图",
    2: "饼图",
    3: "表格",
    4: "散点图",
    5: "其他"
}

# 本地模型量化配置（优化显存占用）
QUANTIZATION_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)


# ===================== 3. 抽象基类（保持兼容） =====================
class BaseMultiModalAnalyzer(ABC):
    """多模态分析器抽象基类"""

    @abstractmethod
    async def analyze_image(
            self,
            local_image_path: str,
            text_context: str = "",
            **kwargs
    ) -> Dict[str, Any]:
        """
        分析图片并返回结构化结果

        参数:
            local_image_path: 本地图片路径
            text_context: 图片相关上下文（如周边文本、来源说明等）
            kwargs: 其他参数（如模型版本、温度等）

        返回:
            结构化分析结果字典（符合StructuredImageAnalysisResult格式）
        """
        pass


# ===================== 4. LangChain集成分析器（核心修改） =====================
class LocalQwenVLAnalyzer(BaseMultiModalAnalyzer):
    """基于LangChain的本地Qwen-VL分析器（替换原生调用）"""

    def __init__(self, model_path: str = "Qwen/Qwen-VL-Chat"):
        self.model_path = model_path
        self.langchain_llm = None
        self.initialized = False
        if TRANSFORMERS_AVAILABLE and LANGCHAIN_AVAILABLE:
            self._init_langchain_pipeline()
        else:
            logging.error("无法初始化本地Qwen-VL：缺少transformers或langchain依赖")

    def _init_langchain_pipeline(self):
        """初始化LangChain HuggingFacePipeline适配器"""
        try:
            # 加载模型和Tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                quantization_config=QUANTIZATION_CONFIG  # 启用4bit量化
            ).eval()

            # 构建文本+图像输入的Pipeline
            def qwen_vl_generate(prompt: str, image_path: str) -> str:
                """Qwen-VL专属生成函数（处理多模态输入）"""
                img = Image.open(image_path).convert("RGB")
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image", "image": img}
                        ]
                    }
                ]
                response = model.chat(tokenizer, messages, max_new_tokens=1024)
                return response

            # 封装为LangChain兼容的LLM
            self.langchain_llm = HuggingFacePipeline(
                pipeline=lambda prompt, image_path: qwen_vl_generate(prompt, image_path)
            )
            self.initialized = True
            logging.info(f"本地Qwen-VL模型（{self.model_path}）LangChain适配器初始化成功")
        except Exception as e:
            logging.error(f"本地Qwen-VL初始化失败：{str(e)}")
            self.initialized = False

    async def analyze_image(
            self,
            local_image_path: str,
            text_context: str = "",
            **kwargs
    ) -> Dict[str, Any]:
        if not self.initialized:
            return {
                "error": "本地Qwen-VL未初始化",
                "structured_result": None,
                "analyzer_type": AnalyzerType.LOCAL_QWEN_VL.value
            }

        try:
            # 构建带结构化要求的Prompt
            prompt = PromptTemplate(
                template=ANALYSIS_PROMPT_TEMPLATE,
                input_variables=["text_context"],
                partial_variables={"format_instructions": format_instructions}
            ).format(text_context=text_context)

            # 异步执行生成（避免阻塞事件循环）
            loop = asyncio.get_event_loop()
            raw_response = await loop.run_in_executor(
                None,
                self.langchain_llm.pipeline,  # 调用自定义Pipeline
                prompt,
                local_image_path
            )

            # 解析结构化输出
            structured_result = parser.parse(raw_response)
            return {
                "error": "",
                "structured_result": structured_result.dict(),
                "analyzer_type": AnalyzerType.LOCAL_QWEN_VL.value,
                "raw_response": raw_response
            }

        except Exception as e:
            logging.error(f"本地Qwen-VL分析失败：{str(e)}")
            return {
                "error": f"本地Qwen-VL错误：{str(e)}",
                "structured_result": None,
                "analyzer_type": AnalyzerType.LOCAL_QWEN_VL.value,
                "raw_response": str(e)
            }


class ZhipuAnalyzer(BaseMultiModalAnalyzer):
    """基于LangChain的智谱AI分析器（GLM-4V）"""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("ZHIPU_API_KEY")
        self.langchain_chat = None
        if API_CLIENT_AVAILABLE and LANGCHAIN_AVAILABLE and self.api_key:
            self._init_langchain_chat()
        else:
            logging.warning("智谱LangChain客户端未初始化：缺少API密钥/依赖")

    def _init_langchain_chat(self):
        """初始化LangChain ChatZhipuAI客户端"""
        try:
            self.langchain_chat = ChatZhipuAI(
                api_key=self.api_key,
                model="glm-4v",  # 智谱多模态模型
                temperature=0.1,  # 降低随机性，保证结构化输出
                max_tokens=1024
            )
            logging.info("智谱GLM-4V LangChain客户端初始化成功")
        except Exception as e:
            logging.error(f"智谱客户端初始化失败：{str(e)}")
            self.langchain_chat = None

    async def analyze_image(
            self,
            local_image_path: str,
            text_context: str = "",
            **kwargs
    ) -> Dict[str, Any]:
        if not self.langchain_chat:
            return {
                "error": "智谱LangChain客户端未初始化",
                "structured_result": None,
                "analyzer_type": AnalyzerType.ZHIPU.value
            }

        try:
            # 图片转Base64（LangChain智谱要求）
            img_b64 = await image_to_base64_async(local_image_path)

            # 构建带结构化要求的Prompt
            prompt = PromptTemplate(
                template=ANALYSIS_PROMPT_TEMPLATE,
                input_variables=["text_context"],
                partial_variables={"format_instructions": format_instructions}
            ).format(text_context=text_context)

            # 构建多模态消息（LangChain标准格式）
            messages = [
                HumanMessage(
                    content=[
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": img_b64}}
                    ]
                )
            ]

            # 调用LangChain Chat接口
            response = await self.langchain_chat.ainvoke(messages)
            raw_response = response.content.strip()

            # 解析结构化输出
            structured_result = parser.parse(raw_response)
            return {
                "error": "",
                "structured_result": structured_result.dict(),
                "analyzer_type": AnalyzerType.ZHIPU.value,
                "raw_response": raw_response
            }

        except Exception as e:
            logging.error(f"智谱GLM-4V分析失败：{str(e)}")
            return {
                "error": f"智谱API错误：{str(e)}",
                "structured_result": None,
                "analyzer_type": AnalyzerType.ZHIPU.value,
                "raw_response": str(e)
            }


class OpenAIAnalyzer(BaseMultiModalAnalyzer):
    """基于LangChain的OpenAI分析器（GPT-4o）"""

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_API_BASE")
        self.langchain_chat = None
        if API_CLIENT_AVAILABLE and LANGCHAIN_AVAILABLE and self.api_key:
            self._init_langchain_chat()
        else:
            logging.warning("OpenAI LangChain客户端未初始化：缺少API密钥/依赖")

    def _init_langchain_chat(self):
        """初始化LangChain ChatOpenAI客户端"""
        try:
            self.langchain_chat = ChatOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                model="gpt-4o",  # OpenAI多模态模型
                temperature=0.1,
                max_tokens=1024
            )
            logging.info("OpenAI GPT-4o LangChain客户端初始化成功")
        except Exception as e:
            logging.error(f"OpenAI客户端初始化失败：{str(e)}")
            self.langchain_chat = None

    async def analyze_image(
            self,
            local_image_path: str,
            text_context: str = "",
            **kwargs
    ) -> Dict[str, Any]:
        if not self.langchain_chat:
            return {
                "error": "OpenAI LangChain客户端未初始化",
                "structured_result": None,
                "analyzer_type": AnalyzerType.OPENAI.value
            }

        try:
            # 图片转Base64（LangChain OpenAI要求）
            img_b64 = await image_to_base64_async(local_image_path)

            # 构建带结构化要求的Prompt
            prompt = PromptTemplate(
                template=ANALYSIS_PROMPT_TEMPLATE,
                input_variables=["text_context"],
                partial_variables={"format_instructions": format_instructions}
            ).format(text_context=text_context)

            # 构建多模态消息（LangChain标准格式）
            messages = [
                HumanMessage(
                    content=[
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": img_b64}}
                    ]
                )
            ]

            # 调用LangChain Chat接口
            response = await self.langchain_chat.ainvoke(messages)
            raw_response = response.content.strip()

            # 解析结构化输出
            structured_result = parser.parse(raw_response)
            return {
                "error": "",
                "structured_result": structured_result.dict(),
                "analyzer_type": AnalyzerType.OPENAI.value,
                "raw_response": raw_response
            }

        except Exception as e:
            logging.error(f"OpenAI GPT-4o分析失败：{str(e)}")
            return {
                "error": f"OpenAI API错误：{str(e)}",
                "structured_result": None,
                "analyzer_type": AnalyzerType.OPENAI.value,
                "raw_response": str(e)
            }


# ===================== 5. 分析器管理器（保持自动降级逻辑） =====================
class MultiModalAnalyzerManager:
    """多模态分析器管理器，实现自动降级逻辑（适配新分析器）"""

    def __init__(
            self,
            model_priority: List[str] = None,
            **kwargs
    ):
        self.model_priority = model_priority or DEFAULT_MODEL_PRIORITY
        self.analyzers = self._init_analyzers(**kwargs)
        self.available_analyzers = self._filter_available_analyzers()

    def _init_analyzers(self, **kwargs) -> Dict[str, BaseMultiModalAnalyzer]:
        """初始化所有LangChain集成分析器"""
        analyzers = {
            AnalyzerType.LOCAL_QWEN_VL.value: LocalQwenVLAnalyzer(
                model_path=kwargs.get("local_qwen_path", "Qwen/Qwen-VL-Chat")
            ),
            AnalyzerType.ZHIPU.value: ZhipuAnalyzer(
                api_key=kwargs.get("zhipu_api_key")
            ),
            AnalyzerType.OPENAI.value: OpenAIAnalyzer(
                api_key=kwargs.get("openai_api_key"),
                base_url=kwargs.get("openai_base_url")
            )
        }
        return analyzers

    def _filter_available_analyzers(self) -> List[BaseMultiModalAnalyzer]:
        """过滤出可用的分析器（按优先级排序）"""
        available = []
        for analyzer_type in self.model_priority:
            if analyzer_type not in self.analyzers:
                continue

            analyzer = self.analyzers[analyzer_type]
            # 可用性检查（适配新分析器的初始化状态）
            if (analyzer_type == AnalyzerType.LOCAL_QWEN_VL.value and
                    hasattr(analyzer, "initialized") and analyzer.initialized):
                available.append(analyzer)
            elif (analyzer_type in [AnalyzerType.ZHIPU.value, AnalyzerType.OPENAI.value] and
                  hasattr(analyzer, "langchain_chat") and analyzer.langchain_chat is not None):
                available.append(analyzer)

        if not available:
            logging.warning("没有可用的多模态分析器，请检查配置")
        return available

    async def analyze_image(
            self,
            local_image_path: str,
            text_context: str = "",
            max_retries: int = 2,
            **kwargs
    ) -> Dict[str, Any]:
        """
        尝试所有可用分析器，实现自动降级

        参数:
            local_image_path: 本地图片路径
            text_context: 图片相关上下文
            max_retries: 每个分析器的重试次数
            kwargs: 传递给具体分析器的参数

        返回:
            包含结构化结果的分析字典
        """
        for analyzer in self.available_analyzers:
            for attempt in range(max_retries + 1):
                try:
                    result = await analyzer.analyze_image(
                        local_image_path=local_image_path,
                        text_context=text_context,
                        **kwargs
                    )
                    # 检查是否成功获取结构化结果
                    if not result["error"] and result["structured_result"]:
                        return result
                except Exception as e:
                    analyzer_type = result.get("analyzer_type", "unknown")
                    logging.error(f"分析器 {analyzer_type} 第{attempt + 1}次尝试失败：{str(e)}")

                if attempt < max_retries:
                    await asyncio.sleep(1 * (attempt + 1))  # 指数退避重试

        # 所有分析器失败时的兜底返回
        return {
            "error": "所有多模态分析器均失败",
            "structured_result": None,
            "analyzer_type": "none",
            "raw_response": "无有效分析结果"
        }


# ===================== 6. 图表校验增强（保持原有功能） =====================
class ChartValidator:
    """图表类型校验器（视觉特征+结构化文本双向验证）"""

    def __init__(self, det_config: Optional[str] = None, det_checkpoint: Optional[str] = None):
        self.detector = None
        if MMDET_AVAILABLE and det_config and det_checkpoint:
            self.detector = init_detector(
                det_config,
                det_checkpoint,
                device='cuda:0' if torch.cuda.is_available() else 'cpu'
            )
            logging.info("图表区域检测器初始化成功")
        else:
            logging.warning("图表区域检测器未初始化：缺少mmdet依赖或配置")

    async def detect_chart_region(self, image_path: str) -> Tuple[bool, Dict[str, Any]]:
        """检测图片中是否包含图表区域"""
        if not self.detector or not MMDET_AVAILABLE:
            return False, {"error": "图表检测器不可用"}

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: inference_detector(self.detector, image_path)
            )

            # 提取置信度>0.5的图表区域
            chart_boxes = []
            for cls_idx, bboxes in enumerate(result.pred_instances.bboxes):
                scores = result.pred_instances.scores
                for bbox, score in zip(bboxes, scores):
                    if score > 0.5:
                        chart_boxes.append({
                            "class": self.detector.CLASSES[cls_idx],
                            "bbox": bbox.tolist(),
                            "score": float(score)
                        })

            is_chart = len(chart_boxes) > 0
            return is_chart, {
                "is_chart": is_chart,
                "chart_boxes": chart_boxes,
                "visual_chart_type": self._infer_chart_type(chart_boxes)
            }
        except Exception as e:
            logging.error(f"图表区域检测失败：{str(e)}")
            return False, {"error": str(e)}

    def _infer_chart_type(self, chart_boxes: List[Dict[str, Any]]) -> str:
        """从视觉特征推断图表类型"""
        if not chart_boxes:
            return "未知"

        class_names = [box["class"].lower() for box in chart_boxes]
        if "bar" in class_names:
            return "柱状图"
        elif "line" in class_names:
            return "折线图"
        elif "pie" in class_names:
            return "饼图"
        elif "table" in class_names:
            return "表格"
        return "其他"

    async def validate_structured_result(
            self,
            image_path: str,
            structured_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """验证视觉特征与结构化分析结果的一致性"""
        if not structured_result:
            return {
                "consistent": False,
                "message": "无结构化分析结果可校验",
                "visual_info": {},
                "text_info": {}
            }

        is_chart, visual_info = await self.detect_chart_region(image_path)
        text_chart_type = structured_result.get("chart_type", "未知")
        visual_chart_type = visual_info.get("visual_chart_type", "未知")

        # 一致性判断逻辑
        if not is_chart:
            consistent = (text_chart_type == "非图表")
            message = f"视觉检测：非图表，文本分析：{text_chart_type}，{'一致' if consistent else '不一致'}"
        else:
            # 支持模糊匹配（如视觉为"柱状图"，文本为"分组柱状图"视为一致）
            consistent = (visual_chart_type in text_chart_type) or (text_chart_type in visual_chart_type)
            message = f"视觉检测：{visual_chart_type}，文本分析：{text_chart_type}，{'一致' if consistent else '不一致'}"

        return {
            "consistent": consistent,
            "message": message,
            "visual_info": visual_info,
            "text_info": {
                "chart_type": text_chart_type,
                "key_data_count": len(structured_result.get("key_data_points", [])),
                "has_business_interpretation": bool(structured_result.get("business_interpretation", ""))
            }
        }


# ===================== 7. 工具函数（优化Base64转换与兼容性） =====================
async def image_to_base64_async(image_path: str) -> str:
    """异步将图像文件转换为Base64编码（LangChain标准输入格式）"""
    try:
        async with aiofiles.open(image_path, "rb") as image_file:
            image_data = await image_file.read()
            # 封装为LangChain要求的Data URL格式
            return f"data:image/jpeg;base64,{base64.b64encode(image_data).decode('utf-8')}"
    except FileNotFoundError:
        raise FileNotFoundError(f"图片文件未找到: {image_path}")
    except Exception as e:
        logging.error(f"图片转Base64失败：{str(e)}")
        raise RuntimeError(f"图片编码错误: {str(e)}")


def get_structured_result_example() -> Dict[str, Any]:
    """返回结构化输出示例（用于测试与文档）"""
    example = StructuredImageAnalysisResult(
        chart_type="折线图",
        axis_info=AxisInfo(
            x_axis="2023年季度",
            y_axis=["营收（亿元）", "同比增长率（%）"],
            unit={"x_axis": "季度", "y_axis_0": "亿元", "y_axis_1": "%"}
        ),
        key_data_points=[
            KeyDataPoint(category="2023Q1", value="15.2亿元", is_peak=False),
            KeyDataPoint(category="2023Q2", value="18.5亿元", is_peak=False),
            KeyDataPoint(category="2023Q3", value="22.1亿元", is_peak=True),
            KeyDataPoint(category="2023Q4", value="20.8亿元", is_peak=False)
        ],
        trend_conclusion="2023年Q1-Q3营收持续增长，Q3达到峰值22.1亿元，Q4略有回落但仍高于Q2水平；同比增长率Q3达最高（25%），Q4降至18%",
        business_interpretation="Q3营收峰值源于新产品线在国内市场的爆发式增长及暑期促销活动；Q4回落主要受行业季节性需求减弱影响，同时海外市场拓展尚未形成规模贡献",
        source="智谱GLM-4V"
    )
    return example.dict()


# ===================== 8. 测试入口（新增，用于验证功能） =====================
async def test_analyzer():
    """测试LangChain集成分析器功能"""
    logging.basicConfig(level=logging.INFO)

    # 配置分析器（根据实际环境填写API密钥）
    analyzer_manager = MultiModalAnalyzerManager(
        model_priority=["zhipu", "openai", "local_qwen_vl"],
        zhipu_api_key=os.getenv("ZHIPU_API_KEY"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_base_url=os.getenv("OPENAI_API_BASE")
    )

    # 测试图片路径（替换为实际图片路径）
    test_image_path = "test_chart.jpg"
    if not os.path.exists(test_image_path):
        logging.error(f"测试图片不存在：{test_image_path}")
        return

    # 执行分析
    logging.info(f"开始分析测试图片：{test_image_path}")
    result = await analyzer_manager.analyze_image(
        local_image_path=test_image_path,
        text_context="该图表为某科技公司2023年营收趋势图，数据来源为公司财报"
    )

    # 输出结果
    logging.info("\n=== 分析结果 ===")
    if result["error"]:
        logging.error(f"分析失败：{result['error']}")
    else:
        logging.info(f"分析器类型：{result['analyzer_type']}")
        logging.info(f"结构化结果：\n{json.dumps(result['structured_result'], ensure_ascii=False, indent=2)}")

        # 执行一致性校验（若启用mmdet）
        validator = ChartValidator(
            det_config="mmdet_config.py",  # 替换为实际配置文件路径
            det_checkpoint="mmdet_checkpoint.pth"  # 替换为实际权重路径
        )
        validation_result = await validator.validate_structured_result(
            image_path=test_image_path,
            structured_result=result["structured_result"]
        )
        logging.info(f"\n=== 一致性校验 ===")
        logging.info(f"校验结果：{validation_result['message']}")


if __name__ == "__main__":
    # 运行测试（需提前配置环境变量和测试图片）
    asyncio.run(test_analyzer())