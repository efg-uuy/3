import asyncio
import re
import time
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from async_image_analysis import AsyncImageAnalysis
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Image, Table, Text, CompositeElement
from unstructured.documents.base import Page
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
import logging
import tiktoken  # 用于精确计算token数量

# -------------------------- 基础配置与日志初始化 --------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(module)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("mineru_pipeline")

# 初始化tokenizer用于计算token数量
try:
    tokenizer = tiktoken.get_encoding("cl100k_base")
    TOKENIZER_AVAILABLE = True
    logger.info("✅ Tokenizer初始化成功")
except Exception as e:
    logger.warning(f"⚠️ Tokenizer初始化失败：{str(e)}，将使用简单分词计数")
    TOKENIZER_AVAILABLE = False

# 检查其他依赖可用性
try:
    from sklearn.feature_extraction.text import TfidfVectorizer

    TFIDF_AVAILABLE = True
    logger.info("✅ TF-IDF依赖加载成功")
except ImportError:
    TFIDF_AVAILABLE = False
    logger.warning("⚠️ TF-IDF依赖缺失，将禁用相关检索功能")

try:
    TABLE_CLASSIFIER_MODEL = "microsoft/table-transformer-table-type-classifier"
    table_tokenizer = AutoTokenizer.from_pretrained(TABLE_CLASSIFIER_MODEL)
    table_model = AutoModelForSequenceClassification.from_pretrained(TABLE_CLASSIFIER_MODEL)
    table_classifier = pipeline(
        "text-classification",
        model=table_model,
        tokenizer=table_tokenizer,
        device=0 if "cuda" in str(AsyncImageAnalysis.get_device()) else -1
    )
    TABLE_MODEL_AVAILABLE = True
    logger.info(f"✅ TableTransformer表格分类模型加载成功（{TABLE_CLASSIFIER_MODEL}）")
except Exception as e:
    TABLE_MODEL_AVAILABLE = False
    logger.warning(f"⚠️ TableTransformer模型加载失败：{str(e)}，将仅使用规则进行表格标注")


# -------------------------- 结构感知分块函数 --------------------------
def count_tokens(text: str) -> int:
    """计算文本的token数量"""
    if not text:
        return 0
    if TOKENIZER_AVAILABLE:
        return len(tokenizer.encode(text))
    else:
        # 简单分词计数作为备选
        return len(text.split())


def merge_elements(elements: List[Any]) -> str:
    """将元素列表合并为文本"""
    merged_text = ""
    for element in elements:
        if hasattr(element, 'text'):
            merged_text += element.text + "\n\n"
        elif isinstance(element, dict) and 'content' in element:
            merged_text += element['content'] + "\n\n"
        elif isinstance(element, str):
            merged_text += element + "\n\n"
    return merged_text.strip()


def structure_aware_chunking(elements: List[Any], max_chunk_tokens: int = 500) -> List[Dict[str, Any]]:
    """
    基于文档结构（标题、表格、段落）的智能分块
    参考Unstructured的元素分类和LangChain的RecursiveCharacterTextSplitter
    """
    chunks = []
    current_chunk = []
    current_tokens = 0

    for element in elements:
        element_text = ""
        element_type = "text"

        # 提取元素文本和类型
        if hasattr(element, 'text'):
            element_text = element.text
        elif isinstance(element, dict) and 'content' in element:
            element_text = element['content']
        elif isinstance(element, str):
            element_text = element

        # 确定元素类型
        if hasattr(element, 'metadata') and hasattr(element.metadata, 'category'):
            element_type = element.metadata.category.lower()
        elif isinstance(element, Table):
            element_type = "table"
        elif isinstance(element, Image):
            element_type = "image"
        elif isinstance(element, CompositeElement):
            element_type = "composite"

        element_tokens = count_tokens(element_text)

        # 处理不同类型的元素
        if "title" in element_type or "heading" in element_type:
            # 标题元素 - 单独作为新块的开头
            if current_chunk:
                chunks.append({
                    "content": merge_elements(current_chunk),
                    "metadata": {"chunk_type": "text", "elements": [type(e).__name__ for e in current_chunk]}
                })
                current_chunk = []
                current_tokens = 0
            current_chunk.append(element)
            current_tokens += element_tokens
        elif element_type == "table" or isinstance(element, Table):
            # 表格元素 - 整体作为一个块（避免切割）
            if current_chunk:
                chunks.append({
                    "content": merge_elements(current_chunk),
                    "metadata": {"chunk_type": "text", "elements": [type(e).__name__ for e in current_chunk]}
                })
                current_chunk = []
                current_tokens = 0
            chunks.append({
                "content": element_text,
                "metadata": {"chunk_type": "table", "element_type": "table"}
            })
        elif element_type == "image" or isinstance(element, Image):
            # 图片元素 - 与上下文文本合并
            if current_tokens + element_tokens > max_chunk_tokens and current_chunk:
                chunks.append({
                    "content": merge_elements(current_chunk),
                    "metadata": {"chunk_type": "text", "elements": [type(e).__name__ for e in current_chunk]}
                })
                current_chunk = [element]
                current_tokens = element_tokens
            else:
                current_chunk.append(element)
                current_tokens += element_tokens
        else:
            # 普通文本元素
            if current_tokens + element_tokens > max_chunk_tokens:
                if current_chunk:
                    chunks.append({
                        "content": merge_elements(current_chunk),
                        "metadata": {"chunk_type": "text", "elements": [type(e).__name__ for e in current_chunk]}
                    })
                current_chunk = [element]
                current_tokens = element_tokens
            else:
                current_chunk.append(element)
                current_tokens += element_tokens

    # 处理剩余元素
    if current_chunk:
        chunks.append({
            "content": merge_elements(current_chunk),
            "metadata": {"chunk_type": "text", "elements": [type(e).__name__ for e in current_chunk]}
        })

    return chunks


# -------------------------- 核心工具函数 --------------------------
def extract_image_metadata(image_element: Image, page_idx: int) -> Dict[str, Any]:
    """从Unstructured的Image元素中提取图片元数据"""
    metadata = {
        "physical_location": {
            "page": page_idx + 1,
            "bbox": getattr(image_element.metadata, 'bbox', None),
            "width_px": int(image_element.metadata.width) if hasattr(image_element.metadata,
                                                                     'width') and image_element.metadata.width else None,
            "height_px": int(image_element.metadata.height) if hasattr(image_element.metadata,
                                                                       'height') and image_element.metadata.height else None
        },
        "image_attributes": {
            "format": getattr(image_element.metadata, 'image_format', None),
            "resolution_dpi": getattr(image_element.metadata, 'resolution', None),
            "size_bytes": getattr(image_element.metadata, 'file_size', None)
        },
        "related_text": {
            "caption": getattr(image_element.metadata, 'caption', ''),
            "context_before": getattr(image_element.metadata, 'context_before', ''),
            "context_after": getattr(image_element.metadata, 'context_after', '')
        },
        "source": {
            "pdf_path": getattr(image_element.metadata, 'filename', ''),
            "element_id": getattr(image_element, 'id', '')
        }
    }
    return metadata


def extract_table_data(table_element: Table) -> List[List[str]]:
    """将Table元素转换为二维列表形式的表格数据"""
    table_content = getattr(table_element.metadata, 'text_content', '') if hasattr(table_element, 'metadata') else ''
    rows = []
    # 简单处理Markdown表格格式
    if table_content.startswith('|'):
        lines = [line.strip() for line in table_content.split('\n') if line.strip()]
        # 过滤分隔线（如|---|...|）
        lines = [line for line in lines if not re.match(r'^\|?[-:|]+\|?$', line)]
        for line in lines:
            # 提取|分隔的单元格内容
            cells = [cell.strip() for cell in re.split(r'\|+', line.strip('|'))]
            rows.append(cells)
    return rows


def annotate_table_semantics(table_element: Table, page_idx: int, context_text: str) -> Dict[str, Any]:
    """表格语义标注：基于规则+TableTransformer实现表格用途和列含义标注"""
    table_content = getattr(table_element.metadata, 'text_content', '') if hasattr(table_element, 'metadata') else ''
    table_columns = getattr(table_element.metadata, 'columns', []) if hasattr(table_element, 'metadata') else []
    table_rows = len(getattr(table_element.metadata, 'rows', [])) if hasattr(table_element, 'metadata') else 0

    # 表格用途分类
    table_purpose = "通用表格"
    purpose_confidence = 0.5

    finance_keywords = {
        "核心财务指标表": ["营业收入", "净利润", "毛利率", "资产负债率", "同比增长", "环比增长"],
        "资产负债表": ["资产", "负债", "所有者权益", "流动资产", "流动负债"],
        "利润表": ["营业收入", "营业成本", "期间费用", "利润总额", "净利润"],
        "现金流量表": ["经营活动", "投资活动", "筹资活动", "现金净流量"],
        "业绩预告表": ["预告净利润", "同比变动", "业绩变动原因", "预告期间"]
    }

    max_match = 0
    matched_purpose = "通用表格"
    for purpose, keywords in finance_keywords.items():
        match_count = sum(1 for kw in keywords if kw in table_content or kw in context_text)
        if match_count > max_match:
            max_match = match_count
            matched_purpose = purpose
    if max_match >= 2:
        table_purpose = matched_purpose
        purpose_confidence = min(0.9, 0.5 + 0.1 * max_match)

    # 模型兜底
    if max_match < 2 and TABLE_MODEL_AVAILABLE:
        try:
            model_input = f"表格内容：{table_content[:500]} 上下文：{context_text[:200]}"
            model_output = table_classifier(model_input, top_k=1)[0]
            model_type_mapping = {
                "financial_report": "核心财务指标表",
                "balance_sheet": "资产负债表",
                "income_statement": "利润表",
                "cash_flow_statement": "现金流量表",
                "other": table_purpose
            }
            table_purpose = model_type_mapping.get(model_output["label"], table_purpose)
            purpose_confidence = model_output["score"]
            logger.info(f"📊 TableTransformer标注表格用途：{table_purpose}（置信度：{purpose_confidence:.3f}）")
        except Exception as e:
            logger.warning(f"⚠️ 表格模型分类失败：{str(e)}，保留规则标注结果")

    # 关键列含义标注
    column_annotations = []
    for col_idx, col_name in enumerate(table_columns):
        col_anno = {
            "column_index": col_idx,
            "column_name": col_name.strip(),
            "semantic_meaning": "未标注",
            "data_type": "未识别",
            "unit": "无"
        }

        # 识别时间维度
        time_patterns = [
            (r"(\d{4})年", "年份", "年"),
            (r"(\d{4})Q[1-4]", "季度", "季度"),
            (r"(\d{4})-(\d{2})", "月份", "月"),
            (r"同比|环比", "增长率", "百分比")
        ]
        for pattern, meaning, unit in time_patterns:
            if re.search(pattern, col_name):
                col_anno["semantic_meaning"] = meaning
                col_anno["unit"] = unit
                break

        # 识别金融指标
        finance_patterns = [
            (r"收入|营收", "营业收入", "万元/亿元"),
            (r"利润|净利", "净利润", "万元/亿元"),
            (r"毛利率|净利率", "利润率", "百分比"),
            (r"资产|负债", "资产/负债规模", "万元/亿元"),
            (r"增长率|增幅", "同比/环比增长率", "百分比")
        ]
        if col_anno["semantic_meaning"] == "未标注":
            for pattern, meaning, unit in finance_patterns:
                if re.search(pattern, col_name):
                    col_anno["semantic_meaning"] = meaning
                    col_anno["unit"] = unit
                    break

        # 识别数据类型
        if re.search(r"\d+(\.\d+)?", col_name) or any(kw in col_name for kw in ["金额", "比率", "增长"]):
            col_anno["data_type"] = "数值型"
        else:
            col_anno["data_type"] = "文本型"

        column_annotations.append(col_anno)

    # 新增：表格内部计算关系挖掘（如“合计=行1+行2”）
    table_data = extract_table_data(table_element)  # 转换为二维列表
    row_relations = []
    # 检查行之间的加法关系（如财务表中的“合计”行）
    for i in range(len(table_data)):
        if table_data[i] and (("合计" in table_data[i][0]) or ("总计" in table_data[i][0])):
            # 尝试匹配前N行的求和
            for n in range(1, min(5, i)):  # 最多前4行
                sum_cells = []
                for col in range(1, len(table_data[i])):  # 从第二列开始（第一列为行名）
                    try:
                        # 计算前n行当前列的总和
                        sum_val = sum(
                            float(table_data[i - k][col].replace(',', ''))
                            for k in range(1, n + 1)
                            if table_data[i - k][col].replace('.', '', 1).replace(',', '').isdigit()
                        )
                        # 对比目标行的值
                        target_val = float(table_data[i][col].replace(',', ''))
                        if abs(target_val - sum_val) < 1e-3:  # 允许微小误差
                            sum_cells.append(col)
                    except (ValueError, IndexError):
                        continue
                # 如果超过一半的列匹配加法关系，则记录该关系
                if len(sum_cells) > 0.5 * (len(table_data[i]) - 1):  # 减去第一列（行名）
                    row_relations.append({
                        "type": "row_sum",
                        "target_row": i,
                        "source_rows": list(range(i - n, i)),
                        "matched_columns": sum_cells,
                        "confidence": round(len(sum_cells) / (len(table_data[i]) - 1), 3)
                    })

    # 生成最终标注结果
    table_annotation = {
        "basic_info": {
            "table_id": getattr(table_element, 'id', ''),
            "page": page_idx + 1,
            "rows": table_rows,
            "columns": len(table_columns),
            "markdown_content": table_content
        },
        "semantic_annotation": {
            "table_purpose": table_purpose,
            "purpose_confidence": round(purpose_confidence, 3),
            "column_annotations": column_annotations,
            "annotated_by": "rule+model" if TABLE_MODEL_AVAILABLE and max_match < 2 else "rule"
        },
        "logical_relations": row_relations,  # 新增的计算关系
        "related_context": context_text[:300]
    }
    return table_annotation


def parse_pdf_with_unstructured(pdf_path: Path) -> List[Dict[str, Any]]:
    """使用Unstructured解析PDF，提取文本、图片（含元数据）、表格（含语义标注）"""
    if not pdf_path.exists() or pdf_path.suffix != ".pdf":
        logger.error(f"❌ 无效PDF路径：{pdf_path}")
        return []

    logger.info(f"📄 开始用Unstructured解析PDF：{pdf_path.name}")

    # 使用Unstructured解析PDF
    elements = partition_pdf(
        filename=str(pdf_path),
        strategy="hi_res",
        extract_images_in_pdf=True,
        extract_tables=True,
        infer_table_structure=True,
        metadata_filename=str(pdf_path),
        chunking_strategy="none",
        max_characters=4000,
        languages=["zh", "en"]
    )

    # 按页码分组元素
    page_groups = {}
    for elem in elements:
        page_idx = getattr(elem.metadata, 'page_number', 1) - 1
        if page_idx not in page_groups:
            page_groups[page_idx] = []
        page_groups[page_idx].append(elem)

    # 处理每一页，生成结构化结果
    pdf_parsed_result = []
    for page_idx in sorted(page_groups.keys()):
        page_elements = page_groups[page_idx]
        page_text = ""
        page_blocks = []

        # 先收集页面完整文本
        for elem in page_elements:
            if isinstance(elem, (Text, CompositeElement)):
                page_text += getattr(elem, 'text', '') + "\n"

        # 应用结构感知分块
        page_chunks = structure_aware_chunking(page_elements)

        # 转换为块格式
        for chunk_idx, chunk in enumerate(page_chunks):
            block_metadata = {
                "element_id": f"page_{page_idx + 1}_chunk_{chunk_idx}",
                "page": page_idx + 1,
                "source_pdf": str(pdf_path),
                "chunk_type": chunk["metadata"].get("chunk_type", "text")
            }

            page_blocks.append({
                "type": chunk["metadata"].get("chunk_type", "text"),
                "content": chunk["content"],
                "metadata": block_metadata
            })

        # 构建页面级结果
        pdf_parsed_result.append({
            "page_idx": page_idx + 1,
            "page_text": page_text.strip(),
            "blocks": page_blocks,
            "source_pdf": str(pdf_path)
        })

    logger.info(
        f"✅ PDF解析完成：{pdf_path.name}（{len(pdf_parsed_result)}页，{sum(len(page['blocks']) for page in pdf_parsed_result)}个块）")
    return pdf_parsed_result


# -------------------------- 其余函数保持不变 --------------------------
async def add_image_desc_to_chunks(
        chunks: List[Dict[str, Any]],
        vlm_provider: str = "zhipu",
        vlm_model: str = "qwen-vl-max"
) -> List[Dict[str, Any]]:
    """为含图像的Chunk补充VLM生成的结构化描述"""
    # 实现代码保持不变
    image_analyzer = AsyncImageAnalysis(provider=vlm_provider, vlm_model=vlm_model)
    updated_chunks = []

    for chunk in chunks:
        if chunk["type"] == "image" and "image_path" in chunk["metadata"]:
            try:
                image_desc = await image_analyzer.analyze_image(
                    local_image_path=chunk["metadata"]["image_path"],
                    text_context=chunk.get("content", "")
                )
                chunk["vlm_description"] = image_desc
            except Exception as e:
                logger.warning(f"⚠️ 图像描述生成失败：{str(e)}")
        updated_chunks.append(chunk)

    return updated_chunks


def slide_window_split(text: str, max_tokens: int, slide_step: int) -> List[str]:
    """使用滑动窗口分割超长文本"""
    if not text:
        return []

    tokens = tokenizer.encode(text) if TOKENIZER_AVAILABLE else text.split()
    chunks = []
    start = 0

    while start < len(tokens):
        end = start + max_tokens
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens) if TOKENIZER_AVAILABLE else ' '.join(chunk_tokens)
        chunks.append(chunk_text)
        start += slide_step

        if start >= len(tokens) - slide_step:
            break

    return chunks


def process_unstructured_result_to_chunks(
        pdf_parsed_result: List[Dict[str, Any]],
        max_tokens: int = 512,
        slide_step: int = 200
) -> List[Dict[str, Any]]:
    """基于Unstructured解析结果分块"""
    all_chunks = []

    for page in pdf_parsed_result:
        for block in page["blocks"]:
            if block["type"] == "text":
                # 处理超长文本
                if count_tokens(block["content"]) > max_tokens:
                    sub_chunks = slide_window_split(block["content"], max_tokens, slide_step)
                    for i, sub_chunk in enumerate(sub_chunks):
                        chunk_metadata = block["metadata"].copy()
                        chunk_metadata["sub_chunk_id"] = i
                        all_chunks.append({
                            "type": "text",
                            "content": sub_chunk,
                            "metadata": chunk_metadata
                        })
                else:
                    all_chunks.append(block)
            else:
                all_chunks.append(block)

    return all_chunks


class KeywordFallbackRetriever:
    """兜底检索器：融合BM25、TF-IDF、规则匹配"""

    def __init__(self, chunks: List[Dict[str, Any]]):
        self.chunks = chunks
        self.texts = [chunk["content"] for chunk in chunks]
        self.tokenized_texts = [text.lower().split() for text in self.texts]
        self.bm25 = BM25Okapi(self.tokenized_texts)

        if TFIDF_AVAILABLE:
            self.vectorizer = TfidfVectorizer(stop_words="english")
            self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """检索与查询相关的块"""
        query_tokens = query.lower().split()
        bm25_scores = self.bm25.get_scores(query_tokens)

        if TFIDF_AVAILABLE:
            query_vec = self.vectorizer.transform([query])
            tfidf_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
            combined_scores = 0.6 * bm25_scores + 0.4 * tfidf_scores
        else:
            combined_scores = bm25_scores

        # 获取top_k结果
        top_indices = np.argsort(combined_scores)[::-1][:top_k]
        return [
            {
                **self.chunks[i],
                "score": float(combined_scores[i])
            }
            for i in top_indices
        ]


def main():
    """主函数：执行从PDF解析→分块→图像描述→表格标注→检索测试的全流程"""
    # 配置
    DATA_DIR = Path("datas")
    OUTPUT_FILE = Path("all_pdf_page_chunks.json")

    # 创建数据目录
    DATA_DIR.mkdir(exist_ok=True)

    # 处理所有PDF文件
    all_chunks = []
    for pdf_path in DATA_DIR.glob("*.pdf"):
        # 解析PDF
        parsed_result = parse_pdf_with_unstructured(pdf_path)
        # 分块处理
        chunks = process_unstructured_result_to_chunks(parsed_result)
        # 添加图像描述
        loop = asyncio.get_event_loop()
        chunks_with_image_desc = loop.run_until_complete(add_image_desc_to_chunks(chunks))
        all_chunks.extend(chunks_with_image_desc)

    # 保存结果
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    logger.info(f"✅ 所有处理完成，共生成{len(all_chunks)}个块，已保存到{OUTPUT_FILE}")

    # 检索测试
    if all_chunks:
        retriever = KeywordFallbackRetriever(all_chunks)
        test_query = "营业收入 同比增长"
        results = retriever.retrieve(test_query)
        logger.info(f"\n📌 检索测试（'{test_query}'）：")
        for i, res in enumerate(results[:3]):
            logger.info(f"第{i + 1}名（得分：{res['score']:.3f}）：{res['content'][:100]}...")


if __name__ == "__main__":
    main()