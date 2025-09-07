import re
import time
import json
import subprocess
import warnings
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi  # 需确保安装：pip install rank-bm25
import logging

# -------------------------- 依赖检查与初始化 --------------------------
# 忽略Camelot警告（如表格边界识别警告）
warnings.filterwarnings("ignore", category=UserWarning, module="camelot")

# 检查Camelot及依赖（Ghostscript是Camelot核心依赖）
CAMELOT_AVAILABLE = False
try:
    import camelot
    from camelot.core import TableList

    # 检查Ghostscript是否安装（Camelot依赖）
    try:
        subprocess.run(["gs", "--version"], capture_output=True, check=True)
        CAMELOT_AVAILABLE = True
        logger.info("✅ Camelot及Ghostscript依赖加载成功")
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("⚠️ Ghostscript未安装，Camelot表格提取功能受限（需安装Ghostscript：https://www.ghostscript.com/）")
except ImportError:
    logger.warning("⚠️ Camelot未安装，将禁用深度表格解析（需安装：pip install camelot-py[cv]）")

# 检查TF-IDF依赖可用性
try:
    from sklearn.feature_extraction.text import TfidfVectorizer

    TFIDF_AVAILABLE = True
    logger.info("✅ TF-IDF依赖加载成功")
except ImportError:
    TFIDF_AVAILABLE = False
    logger.warning("⚠️ TF-IDF依赖缺失，将禁用相关检索功能")

# 日志初始化
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(module)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("mineru_pipeline_table_enhanced")


# -------------------------- 核心功能1：Camelot深度表格解析 --------------------------
def extract_table_with_camelot(pdf_path: str, page_num: int) -> Optional[List[Dict[str, Any]]]:
    """
    使用Camelot提取PDF指定页表格，输出结构化JSON（含行列索引、表头关联、合并单元格补全）
    :param pdf_path: PDF文件绝对路径
    :param page_num: 页码（从1开始）
    :return: 表格结构化数据列表（单页可能含多个表格），格式：
             [
                 {
                     "table_id": "table_<page>_<idx>",
                     "page": 页码,
                     "shape": (行数, 列数),
                     "headers": [{"col_idx": 0, "header_text": "季度", "span": (0,0)}...],  # 表头信息（含合并跨度）
                     "cells": [{"row_idx": 1, "col_idx": 0, "cell_value": "2023Q1", "header关联": "季度"}...],  # 单元格数据
                     "merged_cells": [{"row_range": (0,0), "col_range": (0,2), "value": "2023年季度数据"}...]  # 合并单元格记录
                 }
             ]
    """
    if not CAMELOT_AVAILABLE:
        logger.warning(f"⚠️ Camelot不可用，跳过PDF[{pdf_path}]第{page_num}页表格提取")
        return None

    # 校验输入
    pdf_path_obj = Path(pdf_path)
    if not pdf_path_obj.exists() or pdf_path_obj.suffix != ".pdf":
        logger.error(f"❌ 无效PDF路径：{pdf_path}")
        return None

    try:
        # 使用Camelot Stream模式（适合规则表格，支持合并单元格识别）
        # 配置参数：edge_tol=500（边缘容忍度），table_areas="0,950,800,50"（PDF页面坐标，可根据需求调整）
        tables: TableList = camelot.read_pdf(
            str(pdf_path_obj),
            pages=str(page_num),
            flavor="stream",
            edge_tol=500,
            table_areas=["0,950,800,50"],  # 适配A4纸PDF（上:950, 下:50, 左:0, 右:800）
            suppress_stdout=True  # 抑制Camelot冗余输出
        )

        if tables.n == 0:
            logger.debug(f"ℹ️ PDF[{pdf_path_obj.name}]第{page_num}页未检测到表格")
            return []

        structured_tables = []
        for table_idx, table in enumerate(tables):
            # 1. 基础信息
            table_id = f"table_{page_num}_{table_idx}"
            n_rows, n_cols = table.shape
            merged_cells = []

            # 2. 提取合并单元格（Camelot的merged_cells格式：(row_start, row_end, col_start, col_end)）
            for (r1, r2, c1, c2) in table.merged_cells:
                # 合并单元格的值取左上角单元格
                merged_value = table.data[r1][c1] if r1 < n_rows and c1 < n_cols else ""
                merged_cells.append({
                    "row_range": (r1, r2),
                    "col_range": (c1, c2),
                    "value": merged_value.strip() if merged_value else ""
                })

            # 3. 补全合并单元格数据（将合并单元格值填充到所有被合并的单元格）
            table_data = [row.copy() for row in table.data]
            for merged in merged_cells:
                r1, r2 = merged["row_range"]
                c1, c2 = merged["col_range"]
                merged_val = merged["value"]
                # 填充所有被合并的单元格
                for r in range(r1, r2 + 1):
                    for c in range(c1, c2 + 1):
                        if r < n_rows and c < n_cols:
                            table_data[r][c] = merged_val

            # 4. 识别表头（默认第一行为列表头，支持跨列表头关联）
            headers = []
            if n_rows > 0 and n_cols > 0:
                header_row = table_data[0]  # 第一行为表头行
                for col_idx in range(n_cols):
                    header_text = header_row[col_idx].strip() if header_row[col_idx] else f"列_{col_idx}"
                    # 关联跨列表头（查找当前列是否属于某个跨列合并表头）
                    related_merged_header = ""
                    for merged in merged_cells:
                        mc1, mc2 = merged["col_range"]
                        if mc1 <= col_idx <= mc2 and merged["row_range"][0] == 0:  # 表头行的合并单元格
                            related_merged_header = merged["value"]
                            break
                    headers.append({
                        "col_idx": col_idx,
                        "header_text": header_text,
                        "related_merged_header": related_merged_header,
                        "span": (0, 0)  # 非合并表头默认跨度
                    })

            # 5. 构建单元格数据（关联表头）
            cells = []
            for row_idx in range(1, n_rows):  # 从第2行开始为数据行
                for col_idx in range(n_cols):
                    cell_value = table_data[row_idx][col_idx].strip() if row_idx < len(table_data) and col_idx < len(
                        table_data[row_idx]) else ""
                    # 关联当前单元格对应的表头
                    related_header = headers[col_idx]["header_text"] if col_idx < len(headers) else f"列_{col_idx}"
                    # 关联跨列表头（如有）
                    related_merged_header = headers[col_idx]["related_merged_header"] if col_idx < len(headers) else ""
                    cells.append({
                        "row_idx": row_idx,
                        "col_idx": col_idx,
                        "cell_value": cell_value,
                        "related_header": related_header,
                        "related_merged_header": related_merged_header,
                        "is_merged": any(  # 判断当前单元格是否为合并单元格的一部分
                            merged["row_range"][0] <= row_idx <= merged["row_range"][1] and
                            merged["col_range"][0] <= col_idx <= merged["col_range"][1]
                            for merged in merged_cells
                        )
                    })

            # 6. 组装结构化表格数据
            structured_tables.append({
                "table_id": table_id,
                "page": page_num,
                "pdf_name": pdf_path_obj.name,
                "shape": (n_rows, n_cols),
                "headers": headers,
                "cells": cells,
                "merged_cells": merged_cells,
                "raw_data": table_data  # 保留原始补全后的数据（用于Markdown转换）
            })

        logger.info(f"✅ PDF[{pdf_path_obj.name}]第{page_num}页提取到{len(structured_tables)}个结构化表格")
        return structured_tables

    except Exception as e:
        logger.error(f"❌ Camelot提取表格失败（PDF：{pdf_path_obj.name}，页：{page_num}）：{str(e)}")
        return None


# -------------------------- 核心功能2：表格结构化数据转换（Markdown+JSON双格式） --------------------------
def camelot_table_to_structured_output(camelot_table: Dict[str, Any]) -> Tuple[str, str]:
    """
    将Camelot解析的结构化表格转换为：
    1. Markdown表格（用于LLM理解和展示）
    2. 紧凑JSON（用于检索时的行列精准匹配）
    :param camelot_table: Camelot解析的结构化表格数据
    :return: (markdown_table: 带元信息的Markdown表格, json_table: 紧凑JSON字符串)
    """
    # 校验输入
    required_keys = ["table_id", "page", "shape", "headers", "cells", "raw_data", "merged_cells"]
    if not all(key in camelot_table for key in required_keys):
        logger.warning("⚠️ 表格数据缺失关键字段，无法转换为结构化格式")
        return "[TABLE] 无效表格数据 [/TABLE]", "{}"

    n_rows, n_cols = camelot_table["shape"]
    raw_data = camelot_table["raw_data"]
    headers = camelot_table["headers"]
    merged_cells = camelot_table["merged_cells"]

    # 1. 生成带元信息的Markdown表格（包含合并单元格标注）
    # 表头行（第一行）
    header_cells = [h["header_text"] for h in headers]
    header_line = "| " + " | ".join(header_cells) + " |"
    # 分隔线
    separator_line = "| " + " | ".join(["---"] * n_cols) + " |"
    # 数据行（从第二行开始）
    data_lines = []
    for row_idx in range(1, n_rows):
        if row_idx < len(raw_data):
            row_cells = [cell.strip() if cell else "" for cell in raw_data[row_idx]]
            # 确保行长度与列数一致
            row_cells = row_cells + [""] * (n_cols - len(row_cells)) if len(row_cells) < n_cols else row_cells[:n_cols]
            data_lines.append("| " + " | ".join(row_cells) + " |")

    # 表格元信息（含合并单元格说明）
    merged_info = []
    for merged in merged_cells:
        if merged["value"]:
            merged_info.append(
                f"跨{merged['row_range'][1] - merged['row_range'][0] + 1}行{merged['col_range'][1] - merged['col_range'][0] + 1}列：{merged['value']}")
    merged_info_str = "; ".join(merged_info) if merged_info else "无合并单元格"

    table_meta = (
        f"[STRUCTURED_TABLE_META] 表格ID：{camelot_table['table_id']} | 页码：{camelot_table['page']} | "
        f"行列数：{n_rows}行×{n_cols}列 | 合并单元格：{merged_info_str} [/STRUCTURED_TABLE_META]\n"
    )
    markdown_table = table_meta + header_line + "\n" + separator_line + "\n" + "\n".join(data_lines)
    # 包装为统一标记格式（便于后续检索识别）
    markdown_table = f"[CAMELOT_STRUCTURED_TABLE_START]\n{markdown_table}\n[CAMELOT_STRUCTURED_TABLE_END]"

    # 2. 生成紧凑JSON（用于检索时的行列精准匹配）
    json_table = json.dumps({
        "table_id": camelot_table["table_id"],
        "page": camelot_table["page"],
        "headers": [{"col_idx": h["col_idx"], "text": h["header_text"], "merged": h["related_merged_header"]} for h in
                    headers],
        "cell_index_map": {  # 单元格索引映射（row_idx_col_idx -> 单元格值+表头）
            f"{cell['row_idx']}_{cell['col_idx']}": {
                "value": cell["cell_value"],
                "header": cell["related_header"],
                "merged_header": cell["related_merged_header"]
            } for cell in camelot_table["cells"] if cell["cell_value"]  # 只保留非空单元格
        },
        "merged_cells": merged_cells
    }, ensure_ascii=False)

    return markdown_table, json_table


# -------------------------- 核心功能3：文档分块（融合Camelot表格结构化数据） --------------------------
def slide_window_split(text: str, max_tokens: int, slide_step: int) -> List[str]:
    """使用滑动窗口分割超长文本（兼容Camelot生成的Markdown表格格式）"""
    if not text.strip():
        return []
    # 按空格分词（保留表格标记和特殊字符，不影响检索）
    tokens = text.split()
    sub_paras = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        sub_para = ' '.join(tokens[start:end])
        # 确保表格标记完整性（避免拆分[CAMELOT_STRUCTURED_TABLE_*]标签）
        if "[CAMELOT_STRUCTURED_TABLE_START]" in sub_para and "[CAMELOT_STRUCTURED_TABLE_END]" not in sub_para:
            # 扩展到表格结束标记
            while end < len(tokens) and "[CAMELOT_STRUCTURED_TABLE_END]" not in ' '.join(tokens[start:end]):
                end += 1
            sub_para = ' '.join(tokens[start:end])
        sub_paras.append(sub_para)
        start += slide_step if slide_step > 0 else max_tokens  # 避免步长为0导致死循环
    return sub_paras


def process_chunks_by_logical_structure(
        logical_pages: List[Dict[str, Any]],
        pdf_root_dir: str,  # PDF文件根目录（用于Camelot读取PDF）
        max_tokens: int = 512,
        slide_step: int = 200
) -> List[Dict[str, Any]]:
    """
    基于章节逻辑分块，新增Camelot表格结构化处理：
    1. 对含表格的页面，调用Camelot提取深度结构化表格数据
    2. 每个表格Chunk同时包含Markdown（LLM友好）和JSON（检索友好）两种格式
    3. 保留表格元数据（行列索引、合并单元格、表头关联）供检索使用
    """
    if not logical_pages:
        logger.warning("⚠️ 无待分块的逻辑页（logical_pages为空）")
        return []

    processed_chunks = []
    pdf_root = Path(pdf_root_dir)
    if not pdf_root.exists() or not pdf_root.is_dir():
        logger.error(f"❌ PDF根目录不存在：{pdf_root_dir}")
        return []

    for page_idx, page in enumerate(logical_pages):
        # 提取页面核心信息
        page_content = page.get("content", "").strip()
        pdf_name = page.get("source_pdf", "unknown.pdf")
        physical_page = page.get("physical_page", -1)  # 物理页码（从1开始）
        pdf_path = str(pdf_root / pdf_name)

        if not page_content:
            logger.debug(f"⚠️ 第{page_idx + 1}个逻辑页（PDF：{pdf_name}，页：{physical_page}）内容为空，跳过分块")
            continue

        # 构建Chunk元数据（新增Camelot表格相关字段）
        metadata = {
            "logical_id": page.get("logical_id", f"logic_page_{page_idx}"),
            "physical_page": physical_page,
            "para_simhashes": page.get("para_simhashes", []),
            "block_types": page.get("block_types", []),
            "source_pdf": pdf_name,
            "source_pdf_path": pdf_path,
            "table_info": {  # 新增：Camelot表格信息
                "has_camelot_table": False,
                "table_ids": [],
                "table_count": 0,
                "raw_camelot_data": None  # 存储Camelot原始结构化表格数据
            }
        }

        # 处理表格块：调用Camelot提取深度结构化数据
        if "table" in metadata["block_types"] and physical_page > 0:
            logger.debug(f"🔧 开始处理PDF[{pdf_name}]第{physical_page}页表格（Camelot解析）")
            # 1. 调用Camelot提取表格
            camelot_tables = extract_table_with_camelot(pdf_path, physical_page)
            if not camelot_tables:
                # 降级处理：无Camelot数据时保留原有表格内容
                page_content = f"[UNSTRUCTURED_TABLE]\n{page_content}\n[/UNSTRUCTURED_TABLE]"
                logger.warning(f"⚠️ PDF[{pdf_name}]第{physical_page}页含表格标记，但未提取到Camelot结构化数据")
            else:
                # 2. 转换表格为Markdown+JSON双格式
                table_markdowns = []
                table_jsons = []
                table_ids = []
                for camelot_table in camelot_tables:
                    md_table, json_table = camelot_table_to_structured_output(camelot_table)
                    table_markdowns.append(md_table)
                    table_jsons.append(json_table)
                    table_ids.append(camelot_table["table_id"])
                # 3. 替换页面内容为结构化表格（保留原文本+表格）
                page_content = f"【页面文本内容】\n{page_content}\n\n【结构化表格内容】\n" + "\n\n".join(table_markdowns)
                # 4. 更新元数据中的表格信息
                metadata["table_info"].update({
                    "has_camelot_table": True,
                    "table_ids": table_ids,
                    "table_count": len(camelot_tables),
                    "raw_camelot_data": camelot_tables,  # 保留Camelot原始数据供检索使用
                    "table_json_str": "|||".join(table_jsons)  # 紧凑存储表格JSON（用于检索匹配）
                })
                logger.debug(
                    f"✅ PDF[{pdf_name}]第{physical_page}页表格处理完成（{len(camelot_tables)}个表格，ID：{','.join(table_ids)}）")

        # 处理图像块（保留原有逻辑，与表格处理兼容）
        if any(bt in ["image", "figure", "chart"] for bt in metadata["block_types"]):
            page_content = f"[CHART_MARKER] 图像路径：{page.get('image_path', '未知')} [/CHART_MARKER]\n{page_content}"

        # 按空行分割段落（保留文档逻辑结构）
        paragraphs = re.split(r'\n\s*\n', page_content)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        # 累积段落生成Chunk（控制单Chunk长度，兼容表格Markdown）
        current_chunk = []
        current_token_count = 0

        for para in paragraphs:
            para_tokens = para.split()
            para_token_len = len(para_tokens)

            # 处理超长段落（含表格的段落可能较长，需滑动窗口分割）
            if para_token_len > max_tokens:
                logger.debug(f"🔪 段落超长（{para_token_len} tokens），启用滑动窗口分割（含表格保护）")
                # 先保存当前累积的Chunk
                if current_chunk:
                    processed_chunks.append({
                        "content": '\n\n'.join(current_chunk),
                        "metadata": metadata.copy()
                    })
                    current_chunk = []
                    current_token_count = 0
                # 分割超长段落（确保表格标记不被拆分）
                sub_paras = slide_window_split(para, max_tokens, slide_step)
                for sub_para in sub_paras:
                    processed_chunks.append({
                        "content": sub_para,
                        "metadata": metadata.copy()
                    })
                continue

            # 累积段落至当前Chunk（检查长度是否超限）
            if current_token_count + para_token_len > max_tokens:
                processed_chunks.append({
                    "content": '\n\n'.join(current_chunk),
                    "metadata": metadata.copy()
                })
                current_chunk = [para]
                current_token_count = para_token_len
            else:
                current_chunk.append(para)
                current_token_count += para_token_len

        # 保存当前页面剩余的Chunk
        if current_chunk:
            processed_chunks.append({
                "content": '\n\n'.join(current_chunk),
                "metadata": metadata.copy()
            })

    # 统计表格Chunk数量
    table_chunk_count = sum(1 for c in processed_chunks if c["metadata"]["table_info"]["has_camelot_table"])
    logger.info(
        f"✅ 逻辑分块完成：{len(logical_pages)}个逻辑页 → {len(processed_chunks)}个Chunk（含{table_chunk_count}个Camelot结构化表格Chunk）")
    return processed_chunks


# -------------------------- 核心功能4：增强型检索器（支持Camelot表格行列精准匹配） --------------------------
class CamelotEnhancedRetriever:
    """
    增强型检索器：
    1. 原生支持Camelot结构化表格检索（基于行索引、列索引、表头关联、单元格值的精准匹配）
    2. 保留原有BM25+TF-IDF+金融规则检索能力
    3. 表格检索优先级：行列组合匹配 > 表头+单元格匹配 > 纯关键词匹配
    """

    def __init__(self, all_chunks: List[Dict[str, Any]] = None):
        self.all_chunks = all_chunks or []
        # 检索索引
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.chunk_vectors: Optional[np.ndarray] = None
        self.bm25: Optional[BM25Okapi] = None
        self.bm25_tokenized_corpus: List[List[str]] = []
        # 表格检索专用缓存（预解析表格JSON，提升检索速度）
        self.table_chunk_cache: Dict[str, Dict[str, Any]] = {}  # chunk_id → 解析后的表格数据
        # 规则匹配（新增Camelot表格专属规则）
        self.rule_map: Dict[str, Any] = {}
        # 正则表达式（匹配查询中的行列索引、表格关键词）
        self.number_pattern = re.compile(r"\d+(\.\d+)?(%|元|万元|亿元|年|季|月|日)")
        self.table_idx_pattern = re.compile(r"第(\d+)行|第(\d+)列|行(\d+)|列(\d+)")  # 匹配“第1行”“列2”等索引查询
        self.camelot_table_pattern = re.compile(
            r"\[CAMELOT_STRUCTURED_TABLE_START\](.*?)\[CAMELOT_STRUCTURED_TABLE_END\]", re.DOTALL)

        # 初始化索引、规则和表格缓存
        self._build_all_indices()
        self._preprocess_table_chunks()
        logger.info("✅ Camelot增强型检索器初始化完成（支持表格行列精准检索）")

    def _preprocess_table_chunks(self):
        """预解析含Camelot表格的Chunk，生成检索缓存（避免检索时重复解析JSON）"""
        if not self.all_chunks:
            logger.warning("⚠️ 表格Chunk预解析跳过：无Chunk数据")
            return

        for chunk in self.all_chunks:
            chunk_id = chunk["metadata"]["logical_id"]
            table_info = chunk["metadata"]["table_info"]
            if not table_info["has_camelot_table"] or not table_info["table_json_str"]:
                continue

            # 解析表格JSON字符串（多个表格用|||分隔）
            table_jsons = table_info["table_json_str"].split("|||")
            parsed_tables = []
            for json_str in table_jsons:
                try:
                    parsed_table = json.loads(json_str)
                    parsed_tables.append(parsed_table)
                except json.JSONDecodeError:
                    logger.warning(f"⚠️ 解析Chunk[{chunk_id}]表格JSON失败，跳过该表格")
                    continue

            # 缓存解析后的表格数据（用于快速检索）
            self.table_chunk_cache[chunk_id] = {
                "chunk": chunk,
                "tables": parsed_tables,
                "header_set": set(),  # 所有表头文本集合（用于快速匹配）
                "cell_value_set": set(),  # 所有单元格值集合（用于快速匹配）
                "row_col_index_set": set()  # 所有行列索引对（如"1_0"表示第1行第0列）
            }

            # 构建快速匹配集合
            for table in parsed_tables:
                # 表头集合
                for header in table["headers"]:
                    if header["text"]:
                        self.table_chunk_cache[chunk_id]["header_set"].add(header["text"].lower())
                    if header["merged"]:
                        self.table_chunk_cache[chunk_id]["header_set"].add(header["merged"].lower())
                # 单元格值集合
                for idx_key, cell in table["cell_index_map"].items():
                    if cell["value"]:
                        self.table_chunk_cache[chunk_id]["cell_value_set"].add(cell["value"].lower())
                    # 行列索引对
                    self.table_chunk_cache[chunk_id]["row_col_index_set"].add(idx_key)

        logger.info(f"✅ 表格Chunk预解析完成：{len(self.table_chunk_cache)}个Chunk含可检索表格数据")

    def _build_bm25_index(self) -> None:
        """构建BM25索引（优化Camelot表格Markdown文本的关键词匹配）"""
        if not self.all_chunks:
            logger.warning("⚠️ BM25索引构建失败：无Chunk数据")
            return
        try:
            # 对Chunk内容分词（保留表格标记和行列索引文本）
            self.bm25_tokenized_corpus = [chunk["content"].split() for chunk in self.all_chunks]
            self.bm25 = BM25Okapi(self.bm25_tokenized_corpus)
            logger.info(
                f"✅ BM25索引构建完成（覆盖{len(self.all_chunks)}个Chunk，含{len(self.table_chunk_cache)}个表格Chunk）")
        except Exception as e:
            logger.error(f"❌ BM25索引构建失败：{str(e)}")
            self.bm25 = None

    def _build_tfidf_index(self) -> None:
        """构建TF-IDF索引（支持Camelot表格结构化文本的相似度匹配）"""
        if not TFIDF_AVAILABLE or not self.all_chunks:
            logger.warning("⚠️ TF-IDF索引构建跳过：依赖缺失或无Chunk数据")
            return
        try:
            chunk_texts = [chunk["content"] for chunk in self.all_chunks]
            self.tfidf_vectorizer = TfidfVectorizer(
                stop_words="english",  # 中文可替换为自定义停用词表
                ngram_range=(1, 5),  # 扩展为5元语法，更好匹配“行索引+列索引+表头”组合
                max_features=20000,  # 增加特征数，覆盖表格行列索引和表头
                token_pattern=r"(?u)\b\w+\b|第\d+[行列]|行\d+|列\d+"  # 新增行列索引分词规则
            )
            self.chunk_vectors = self.tfidf_vectorizer.fit_transform(chunk_texts)
            logger.info(
                f"✅ TF-IDF索引构建完成：{len(self.all_chunks)}个Chunk，{len(self.tfidf_vectorizer.vocabulary_)}个特征（含表格行列索引特征）")
        except Exception as e:
            logger.error(f"❌ TF-IDF索引构建失败：{str(e)}")
            self.tfidf_vectorizer = None
            self.chunk_vectors = None

    def _build_rule_map(self) -> None:
        """
        构建增强型规则映射：
        - 保留原有金融关键词规则
        - 新增Camelot表格专属规则（行列索引匹配、表头关联匹配、单元格值精准匹配等）
        """
        self.rule_map = {
            # 1. Camelot表格优先级规则（得分最高）
            "表格行列索引精准匹配": lambda c, q, q_idx: self._match_table_row_col(c, q_idx),  # 匹配“第2行第3列”
            "表格表头+单元格值组合匹配": lambda c, q, q_idx: self._match_table_header_cell(c, q),  # 匹配“季度 2023Q1”
            "表格跨列表头匹配": lambda c, q, q_idx: self._match_table_merged_header(c, q),  # 匹配“2023年季度数据 净利润”
            # 2. 基础表格规则
            "含Camelot结构化表格": lambda c, q, q_idx: c["metadata"]["table_info"]["has_camelot_table"],
            # 3. 原有金融规则
            "净利润": lambda c, q, q_idx: "净利润" in c["content"] or "net profit" in c["content"].lower(),
            "营业收入": lambda c, q, q_idx: "营业收入" in c["content"] or "revenue" in c["content"].lower(),
            "同比增长率": lambda c, q, q_idx: "同比增长" in c["content"] or "year-on-year" in c["content"].lower(),
            "资产减值损失": lambda c, q, q_idx: "资产减值" in c["content"] or "impairment" in c["content"].lower(),
            "毛利率": lambda c, q, q_idx: "毛利率" in c["content"] or "gross margin" in c["content"].lower(),
        }
        logger.info("✅ 增强型规则映射构建完成（含6条Camelot表格专属规则）")

    def _parse_query_row_col(self, query: str) -> List[Tuple[int, int]]:
        """解析查询中的行列索引（如“第2行第3列”→ [(2,3)]，“第1行 第4列”→ [(1,4)]）"""
        idx_matches = self.table_idx_pattern.findall(query)
        row_cols = []
        row_idx = None
        col_idx = None
        for match in idx_matches:
            # match格式：("第1行"→("1",""), "列2"→("","2"), "行3"→("3",""), "第5列"→("","5"))
            if match[0]:  # 行索引（如“第1行”“行3”）
                row_idx = int(match[0])
            if match[1]:  # 列索引（如“第3列”“列2”）
                col_idx = int(match[1])
            # 当行列索引都找到时，添加到列表并重置
            if row_idx is not None and col_idx is not None:
                row_cols.append((row_idx, col_idx))
                row_idx = None
                col_idx = None
        return row_cols

    def _match_table_row_col(self, chunk: Dict[str, Any], query_row_cols: List[Tuple[int, int]]) -> bool:
        """检查表格Chunk是否包含查询中的行列索引对应的单元格"""
        chunk_id = chunk["metadata"]["logical_id"]
        if chunk_id not in self.table_chunk_cache:
            return False
        # 检查每个查询的行列索引是否在Chunk的表格中存在
        for (row, col) in query_row_cols:
            idx_key = f"{row}_{col}"
            for table in self.table_chunk_cache[chunk_id]["tables"]:
                if idx_key in table["cell_index_map"]:
                    return True
        return False

    def _match_table_header_cell(self, chunk: Dict[str, Any], query: str) -> bool:
        """检查表格Chunk是否同时包含查询中的表头和单元格值"""
        chunk_id = chunk["metadata"]["logical_id"]
        if chunk_id not in self.table_chunk_cache:
            return False
        query_lower = query.lower()
        # 检查是否同时匹配表头和单元格值
        has_header = any(h in query_lower for h in self.table_chunk_cache[chunk_id]["header_set"])
        has_cell = any(c in query_lower for c in self.table_chunk_cache[chunk_id]["cell_value_set"])
        return has_header and has_cell

    def _match_table_merged_header(self, chunk: Dict[str, Any], query: str) -> bool:
        """检查表格Chunk是否包含查询中的跨列表头及关联内容"""
        chunk_id = chunk["metadata"]["logical_id"]
        if chunk_id not in self.table_chunk_cache:
            return False
        query_lower = query.lower()
        # 检查是否包含跨列表头，且关联普通表头/单元格值
        merged_headers = [h["merged"] for table in self.table_chunk_cache[chunk_id]["tables"] for h in table["headers"]
                          if h["merged"]]
        has_merged_header = any(mh.lower() in query_lower for mh in merged_headers)
        if not has_merged_header:
            return False
        # 同时需要匹配关联的普通表头或单元格值
        has_related = any(
            h in query_lower for h in self.table_chunk_cache[chunk_id]["header_set"]
        ) or any(
            c in query_lower for c in self.table_chunk_cache[chunk_id]["cell_value_set"]
        )
        return has_related

    def _build_all_indices(self) -> None:
        """批量构建所有索引和规则"""
        self._build_bm25_index()
        self._build_tfidf_index()
        self._build_rule_map()

    def update_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """更新Chunk数据并重建索引/表格缓存（支持动态添加含Camelot表格的文档）"""
        self.all_chunks = chunks
        self._build_all_indices()
        self._preprocess_table_chunks()
        table_chunk_count = sum(1 for c in chunks if c["metadata"]["table_info"]["has_camelot_table"])
        logger.info(
            f"✅ 检索器Chunk更新完成：当前共{len(self.all_chunks)}个Chunk（含{table_chunk_count}个Camelot表格Chunk，{len(self.table_chunk_cache)}个可检索表格Chunk）")

    def bm25_search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """BM25检索（优化Camelot表格Markdown文本的关键词匹配）"""
        if not self.bm25 or not self.all_chunks:
            return []
        try:
            tokenized_query = query.split()
            scores = self.bm25.get_scores(tokenized_query)
            top_indices = np.argsort(scores)[::-1][:top_k]
            return [self.all_chunks[i] for i in top_indices]
        except Exception as e:
            logger.error(f"❌ BM25检索失败：{str(e)}")
            return []

    def tfidf_search(self, query: str, top_k: int = 10) -> List[Tuple[Dict[str, Any], float]]:
        """TF-IDF检索（支持Camelot表格结构化文本的相似度匹配）"""
        if not TFIDF_AVAILABLE or not self.tfidf_vectorizer or self.chunk_vectors is None:
            return []
        try:
            query_vector = self.tfidf_vectorizer.transform([query])
            similarities = cosine_similarity(query_vector, self.chunk_vectors)[0]
            top_indices = np.argsort(similarities)[::-1][:top_k]
            return [(self.all_chunks[i], float(similarities[i])) for i in top_indices]
        except Exception as e:
            logger.error(f"❌ TF-IDF检索失败：{str(e)}")
            return []

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        增强型检索执行逻辑：
        1. 优先BM25召回候选Chunk（含Camelot表格Chunk）
        2. 规则匹配（按表格规则优先级打分，表格匹配得分 > 金融关键词得分）
        3. TF-IDF补充相似度匹配
        4. 综合排序（得分降序 + 表格Chunk优先）
        """
        start_time = time.time()
        if not self.all_chunks:
            logger.error("❌ 检索失败：无可用Chunk数据")
            return []

        # 预处理查询：解析行列索引（用于表格精准匹配）
        query_row_cols = self._parse_query_row_col(query)
        query_lower = query.lower()

        # 1. BM25召回候选（取2倍top_k，扩大表格Chunk覆盖）
        bm25_candidates = self.bm25_search(query, top_k=top_k * 2)
        if not bm25_candidates:
            logger.warning("⚠️ BM25未召回候选，使用全量Chunk匹配")
            bm25_candidates = self.all_chunks[:top_k * 2]

        # 2. 规则匹配（按规则优先级分配得分，表格规则权重更高）
        rule_matched = []
        for chunk in bm25_candidates:
            match_score = 0.0
            # 遍历所有规则，按优先级计算得分
            for rule_name, rule_func in self.rule_map.items():
                if rule_func(chunk, query, query_row_cols):
                    # 按规则优先级分配得分（表格规则得分 > 金融规则）
                    if "表格行列索引精准匹配" in rule_name:
                        match_score += 5.0  # 最高优先级：行列索引精准匹配
                    elif "表格表头+单元格值组合匹配" in rule_name:
                        match_score += 4.0  # 高优先级：表头+单元格组合
                    elif "表格跨列表头匹配" in rule_name:
                        match_score += 3.5  # 中高优先级：跨列表头关联
                    elif "含Camelot结构化表格" in rule_name:
                        match_score += 2.0  # 基础表格得分
                    else:  # 原有金融规则
                        match_score += 1.0

            # 额外加分：查询与表格数字/单位匹配（增强数值型表格检索）
            if chunk["metadata"]["table_info"]["has_camelot_table"]:
                query_numbers = set(self.number_pattern.findall(query))
                chunk_numbers = set(self.number_pattern.findall(chunk["content"]))
                if query_numbers & chunk_numbers:
                    match_score += 1.5 * len(query_numbers & chunk_numbers)  # 数字匹配加分

            # 保留有匹配得分的Chunk
            if match_score > 0:
                rule_matched.append((chunk, match_score))

        # 3. TF-IDF补充匹配（过滤已在规则匹配中的Chunk）
        tfidf_matched = self.tfidf_search(query, top_k=top_k)
        tfidf_matched = [
            (c, s * 1.0) for c, s in tfidf_matched
            if c not in [rc[0] for rc in rule_matched]
        ]

        # 4. 综合排序（得分降序 + 表格Chunk优先）
        all_candidates = rule_matched + \
                         [(c, 0.8) for c in bm25_candidates if c not in [rc[0] for rc in rule_matched]] + \
                         tfidf_matched

        # 处理无候选的极端情况
        if not all_candidates:
            all_candidates = [(chunk, 0.1) for chunk in self.all_chunks[:top_k]]

        # 排序规则：1. 得分降序 2. 表格Chunk优先 3. 短文本优先
        all_candidates.sort(
            key=lambda x: (
                -x[1],
                -1 if x[0]["metadata"]["table_info"]["has_camelot_table"] else 1,
                len(x[0]["content"])
            )
        )

        # 格式化最终结果（补充表格检索详情）
        final_results = []
        for chunk, score in all_candidates[:top_k]:
            # 标记检索命中类型（细分表格匹配类型）
            retrieval_type = []
            chunk_id = chunk["metadata"]["logical_id"]
            has_camelot = chunk["metadata"]["table_info"]["has_camelot_table"]

            if has_camelot:
                retrieval_type.append("camelot_table")
                # 细分表格匹配子类型
                if self._match_table_row_col(chunk, query_row_cols):
                    retrieval_type.append("row_col_exact_match")
                if self._match_table_header_cell(chunk, query):
                    retrieval_type.append("header_cell_match")
                if self._match_table_merged_header(chunk, query):
                    retrieval_type.append("merged_header_match")
            else:
                retrieval_type.append("text")

            # 补充金融规则命中类型
            for rule_name in self.rule_map.keys():
                if "表格" not in rule_name and self.rule_map[rule_name](chunk, query, query_row_cols):
                    retrieval_type.append(rule_name.replace(" ", "_").lower())

            # 补充TF-IDF/BM25标记
            if any(chunk == tc[0] for tc in tfidf_matched):
                retrieval_type.append("tfidf")
            elif chunk in bm25_candidates and chunk not in [rc[0] for rc in rule_matched]:
                retrieval_type.append("bm25")

            # 提取表格匹配详情（用于调试和展示）
            table_detail = {}
            if has_camelot and chunk_id in self.table_chunk_cache:
                matched_cells = []
                for (row, col) in query_row_cols:
                    idx_key = f"{row}_{col}"
                    for table in self.table_chunk_cache[chunk_id]["tables"]:
                        if idx_key in table["cell_index_map"]:
                            cell = table["cell_index_map"][idx_key]
                            matched_cells.append({
                                "table_id": table["table_id"],
                                "row_idx": row,
                                "col_idx": col,
                                "cell_value": cell["value"],
                                "related_header": cell["header"],
                                "related_merged_header": cell["merged_header"]
                            })
                table_detail = {
                    "table_ids": chunk["metadata"]["table_info"]["table_ids"],
                    "matched_cells": matched_cells,
                    "table_count": chunk["metadata"]["table_info"]["table_count"]
                }

            final_results.append({
                **chunk,
                "retrieval_info": {
                    "similarity_score": round(score, 4),
                    "retrieval_type": " + ".join(list(set(retrieval_type))),  # 去重
                    "model_version": "camelot_enhanced_retriever_v1.0",
                    "query": query,
                    "query_row_cols": query_row_cols,  # 解析后的行列索引
                    "table_detail": table_detail,  # 表格匹配详情
                    "time_cost_ms": round((time.time() - start_time) * 1000, 2)
                }
            })

        logger.info(
            f"✅ 检索完成：查询「{query}」→ {len(final_results)}个结果（耗时{round((time.time() - start_time) * 1000, 2)}ms，表格Chunk：{sum(1 for res in final_results if res['metadata']['table_info']['has_camelot_table'])}个）")
        return final_results


# -------------------------- 主流程：PDF加载-Camelot解析-分块-检索全链路 --------------------------
def main():
    """主函数：执行“PDF加载→Camelot表格深度解析→逻辑分块→增强检索”全流程"""
    # 配置参数（可根据项目调整）
    config = {
        "pdf_root_dir": "_multi_rag/pdf_files",  # PDF文件根目录（存放待解析的PDF）
        "mineru_middle_dir": "_multi_rag/data_base_json_content",  # MinerU生成的middle_json目录
        "output_chunks_path": Path("_multi_rag/all_pdf_chunks_with_camelot_table.json"),  # 输出含Camelot表格的Chunk
        "max_chunk_tokens": 512,  # 单Chunk最大token数
        "slide_step": 200,  # 滑动窗口步长
        "test_queries": [
            "第1行第2列 净利润",  # 测试“行列索引+表头”精准匹配
            "2023年季度数据 2023Q3 营收",  # 测试“跨列表头+单元格值”匹配
            "第2行 毛利率 25%",  # 测试“行索引+表头+数值”匹配
            "资产减值损失 万元 第3列",  # 测试“金融关键词+单位+列索引”匹配
            "同比增长率 2024Q1 第4行"  # 测试“金融指标+时间+行索引”匹配
        ]
    }

    # 步骤1：加载MinerU生成的logical_pages（基础文档结构）
    logger.info(f"📥 开始加载MinerU逻辑页（输入目录：{config['mineru_middle_dir']}）")
    logical_pages = []
    mineru_middle_dir = Path(config["mineru_middle_dir"])
    if not mineru_middle_dir.exists():
        logger.error(f"❌ MinerU逻辑页目录不存在：{config['mineru_middle_dir']}")
        return

    # 遍历每个PDF的MinerU解析结果
    for pdf_subdir in mineru_middle_dir.iterdir():
        if not pdf_subdir.is_dir():
            continue
        middle_json_path = pdf_subdir / "auto" / f"{pdf_subdir.name}_middle.json"
        if not middle_json_path.exists():
            logger.warning(f"⚠️ 未找到{pdf_subdir.name}的middle_json文件，跳过")
            continue

        # 读取并解析middle_json（提取基础页面信息）
        try:
            with open(middle_json_path, "r", encoding="utf-8") as f:
                middle_data = json.load(f)
            pdf_name = pdf_subdir.name
            pdf_path = str(Path(config["pdf_root_dir"]) / f"{pdf_name}.pdf")  # 关联原始PDF文件

            # 遍历每个逻辑页，补充基础元数据
            for page in middle_data.get("logical_pages", []):
                physical_page = page.get("physical_page", -1)
                # 从原始页面blocks提取块类型（text/table/image等）
                for raw_page in middle_data["pdf_info"]["pages"]:
                    if raw_page["page_idx"] == physical_page:
                        page["block_types"] = [b["type"] for b in raw_page["blocks"]]
                        # 提取图像路径（保留原有逻辑）
                        image_blocks = [b for b in raw_page["blocks"] if b["type"] == "image" and "path" in b]
                        page["image_path"] = image_blocks[0]["path"] if image_blocks else None
                        break
                # 补充来源PDF信息
                page["source_pdf"] = f"{pdf_name}.pdf"
                page["source_pdf_path"] = pdf_path
                logical_pages.append(page)

            logger.info(
                f"✅ 加载{pdf_name}：{len(middle_data.get('logical_pages', []))}个逻辑页（块类型：{set(b['type'] for p in middle_data.get('logical_pages', []) for b in middle_data['pdf_info']['pages'][0]['blocks'])}）")
        except Exception as e:
            logger.error(f"❌ 加载{pdf_subdir.name}失败：{str(e)}，跳过该PDF")
            continue

    if not logical_pages:
        logger.error("❌ 未加载到任何逻辑页数据，流程终止")
        return
    logger.info(f"✅ 逻辑页加载完成：共{len(logical_pages)}个逻辑页（来自{len(list(mineru_middle_dir.iterdir()))}个PDF）")

    # 步骤2：基于章节逻辑分块（融入Camelot表格结构化数据）
    logger.info(f"\n🔧 开始分块（含Camelot表格深度解析，max_tokens={config['max_chunk_tokens']}）")
    chunks_with_camelot = process_chunks_by_logical_structure(
        logical_pages=logical_pages,
        pdf_root_dir=config["pdf_root_dir"],
        max_tokens=config["max_chunk_tokens"],
        slide_step=config["slide_step"]
    )
    if not chunks_with_camelot:
        logger.error("❌ 分块失败，未生成任何Chunk")
        return

    # 步骤3：保存含Camelot表格的Chunk结果
    logger.info(f"\n💾 保存分块结果（输出路径：{config['output_chunks_path']}）")
    try:
        config["output_chunks_path"].parent.mkdir(parents=True, exist_ok=True)
        with open(config["output_chunks_path"], "w", encoding="utf-8") as f:
            json.dump(chunks_with_camelot, f, ensure_ascii=False, indent=2)
        camelot_table_chunk_count = sum(
            1 for c in chunks_with_camelot if c["metadata"]["table_info"]["has_camelot_table"])
        logger.info(
            f"✅ 结果保存完成：共{len(chunks_with_camelot)}个Chunk，其中{camelot_table_chunk_count}个含Camelot结构化表格数据")
    except Exception as e:
        logger.error(f"❌ 保存分块结果失败：{str(e)}")
        return

    # 步骤4：初始化Camelot增强型检索器并测试表格检索
    logger.info("\n" + "=" * 80)
    logger.info("🔍 开始测试Camelot增强型表格检索")
    logger.info("=" * 80)
    retriever = CamelotEnhancedRetriever(chunks=chunks_with_camelot)
    for idx, query in enumerate(config["test_queries"], 1):
        logger.info(f"\n【测试查询{idx}】：{query}")
        logger.info("-" * 60)
        results = retriever.retrieve(query, top_k=2)
        for res_idx, res in enumerate(results, 1):
            # 基础检索信息
            retrieval_info = res["retrieval_info"]
            logger.info(
                f"结果{res_idx} - 相似度：{retrieval_info['similarity_score']} | 检索类型：{retrieval_info['retrieval_type']}")
            logger.info(f"来源PDF：{res['metadata']['source_pdf']} | 页码：{res['metadata']['physical_page']}")

            # 表格匹配详情（如有）
            if res["metadata"]["table_info"]["has_camelot_table"]:
                table_detail = retrieval_info["table_detail"]
                logger.info(
                    f"表格ID：{','.join(table_detail['table_ids'])} | 匹配单元格数：{len(table_detail['matched_cells'])}")
                for cell in table_detail["matched_cells"]:
                    logger.info(
                        f"  - 单元格（行{cell['row_idx']}列{cell['col_idx']}）：{cell['cell_value']}（关联表头：{cell['related_header']}，跨列表头：{cell['related_merged_header']}）")

            # 内容预览（取前300字符，避免输出过长）
            content_preview = res["content"][:300].replace("\n", " ") + "..." if len(res["content"]) > 300 else res[
                "content"].replace("\n", " ")
            logger.info(f"内容预览：{content_preview}")
            logger.info("")

    logger.info("🎉 全流程执行完成（Camelot表格深度解析与精准检索功能已集成）")


if __name__ == "__main__":
    main()