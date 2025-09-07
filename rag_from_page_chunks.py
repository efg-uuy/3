import json
import os
import time
import uuid
import asyncio
import concurrent.futures
import random
import torch
import numpy as np
from rank_bm25 import BM25Okapi
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
import sys
import re
from collections import defaultdict
from loguru import logger

sys.path.append(os.path.dirname(__file__))
from get_text_embedding import get_text_embedding_with_entities
from mineru_parse_pdf import paragraph_simhash
from cache_manager import VersionedCacheManager

# 确保依赖安装提示
required_packages = {
    "python-dotenv": "pip install python-dotenv",
    "openai": "pip install openai",
    "redis": "pip install redis",
    "pymilvus": "pip install pymilvus==2.4.3",
    "sentence-transformers": "pip install sentence-transformers",
    "scikit-learn": "pip install scikit-learn",
    "FlagEmbedding": "pip install FlagEmbedding",
    "rank-bm25": "pip install rank-bm25",
    "transformers": "pip install transformers",
    "bitsandbytes": "pip install bitsandbytes",
    "langchain": "pip install langchain langchain-community",
    "langchain-openai": "pip install langchain-openai",
    "auto-gptq": "pip install auto-gptq"
}
for pkg, install_cmd in required_packages.items():
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        print(f"警告：未安装{pkg}，请执行命令：{install_cmd}")

# 导入LangChain组件
from langchain.retrievers import BM25Retriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from langchain.llms import AutoGPTQForCausalLM

# 导入重排与量化模型
from FlagEmbedding import FlagReranker
from transformers import AutoTokenizer, BitsAndBytesConfig, GenerationConfig
from auto_gptq import AutoGPTQForCausalLM as GPTQModel

# 基础依赖兼容处理
try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = lambda: None

try:
    from openai import OpenAI, RateLimitError
except ImportError:
    class OpenAI:
        def __init__(self, *args, **kwargs):
            raise ImportError("请安装openai包：pip install openai")

        def chat(self, *args, **kwargs):
            pass


    class RateLimitError(Exception):
        pass

try:
    import redis
except ImportError:
    class MockRedis:
        def __init__(self, *args, **kwargs):
            self.data = {}

        def setex(self, key, expire, value):
            self.data[key] = (value, time.time() + expire)

        def get(self, key):
            val, exp = self.data.get(key, (None, 0))
            return val if time.time() < exp else None

        def delete(self, key):
            if key in self.data:
                del self.data[key]

        def lpush(self, key, value):
            if key not in self.data:
                self.data[key] = []
            self.data[key].insert(0, value)


    redis = MockRedis

# Milvus兼容处理
try:
    from pymilvus import (
        connections, FieldSchema, CollectionSchema, DataType,
        Collection, utility, Partition
    )

    MILVUS_AVAILABLE = True
except ImportError:
    MILVUS_AVAILABLE = False
    print("⚠️ Milvus未安装，将回退到内存模式（性能较差）")

# TF-IDF兼容处理
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    TFIDF_AVAILABLE = True
except ImportError:
    TFIDF_AVAILABLE = False
    print("⚠️ scikit-learn未安装，关键词检索功能受限")

# 加载环境变量
load_dotenv()
EMBEDDING_MODEL_VERSION = os.getenv("EMBEDDING_MODEL_VERSION", "bge-m3-v202405")
FINETUNED_LLM_PATH = os.getenv("FINETUNED_LLM_PATH", "./lora_model")
RERANKER_MODEL_PATH = os.getenv("RERANKER_MODEL_PATH", "BAAI/bge-reranker-v2")
GPTQ_QUANT_BITS = int(os.getenv("GPTQ_QUANT_BITS", 4))
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")


# ===================== 1. 数据模型定义 =====================
class SubQuestion(BaseModel):
    """结构化子问题模型"""
    sub_question: str = Field(description="分解后的子问题")
    question_type: str = Field(description="子问题类型（text/table/chart）")
    required_docs: List[str] = Field(description="解决该子问题需要的文档ID列表")
    dependency: Optional[str] = Field(description="依赖的其他子问题ID（无依赖为None）")


class TableQuery(BaseModel):
    """表格单元格检索模型"""
    row_keywords: List[str] = Field(description="行关键词（如2023Q3、华东地区）")
    col_keywords: List[str] = Field(description="列关键词（如净利润、营收）")
    aggregation: Optional[str] = Field(description="聚合操作（sum/avg/max，无则为None）")


# 初始化解析器
subq_parser = PydanticOutputParser(pydantic_object=SubQuestion)
table_parser = PydanticOutputParser(pydantic_object=TableQuery)


# ===================== 2. 混合检索框架实现 =====================
def init_multimodal_retrievers(all_chunks, embedding_model):
    """初始化多模态检索器（BM25 + 向量 + 重排）"""
    # 转换为LangChain Document格式
    documents = []
    for chunk in all_chunks:
        doc = Document(
            page_content=chunk["content"],
            metadata={
                "id": chunk["id"],
                "chunk_type": chunk["metadata"].get("chunk_type", "text"),
                "file_name": chunk["metadata"].get("file_name", ""),
                "page": chunk["metadata"].get("page", 0),
                "doc_id": chunk["metadata"].get("doc_id", ""),
                "chunk_id": chunk["id"]  # 添加chunk_id用于RRF融合
            }
        )
        documents.append(doc)

    # 1. 初始化BM25检索器（关键词匹配，适合金融术语）
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = 20  # 粗召回20条

    # 2. 初始化向量检索器（语义匹配）
    vector_retriever = Chroma.from_documents(
        documents,
        embedding=embedding_model
    ).as_retriever(search_kwargs={"k": 20})  # 粗召回20条

    # 3. 初始化重排器（精排）
    try:
        from langchain.llms import OpenAI as LangChainOpenAI
        llm_model = LangChainOpenAI(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model="gpt-3.5-turbo-instruct",
            temperature=0.1
        )
        compressor = LLMChainExtractor.from_llm(llm_model)
        rerank_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=vector_retriever  # 以向量检索为基础，可替换为融合结果
        )
    except Exception as e:
        logger.warning(f"无法初始化LLMChainExtractor，使用默认重排器: {str(e)}")
        rerank_retriever = vector_retriever

    return bm25_retriever, vector_retriever, rerank_retriever


def rrf_fusion(bm25_results, vector_results, k=60):
    """RRF融合算法（避免单一检索偏差）"""
    rrf_scores = {}
    # 计算BM25结果得分
    for rank, doc in enumerate(bm25_results):
        doc_id = doc.metadata.get("chunk_id", str(id(doc)))  # 使用chunk_id或对象ID
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)

    # 计算向量检索结果得分
    for rank, doc in enumerate(vector_results):
        doc_id = doc.metadata.get("chunk_id", str(id(doc)))  # 使用chunk_id或对象ID
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)

    # 按得分排序并返回
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

    # 创建ID到文档的映射
    id_to_doc = {}
    for doc in bm25_results + vector_results:
        doc_id = doc.metadata.get("chunk_id", str(id(doc)))
        id_to_doc[doc_id] = doc

    # 返回融合后的Top30结果
    return [id_to_doc[doc_id] for doc_id in sorted_ids[:30] if doc_id in id_to_doc]


def hybrid_retrieval_with_rerank(query, all_chunks, embedding_model, llm_model=None, top_k=5):
    """混合检索流程：BM25 + 向量 + RRF融合 + 重排"""
    # 初始化多模态检索器
    bm25_retriever, vector_retriever, rerank_retriever = init_multimodal_retrievers(all_chunks, embedding_model)

    # 多路召回
    bm25_results = bm25_retriever.get_relevant_documents(query)
    vector_results = vector_retriever.get_relevant_documents(query)

    # RRF融合
    fused_results = rrf_fusion(bm25_results, vector_results)

    # 重排（精排）
    if hasattr(rerank_retriever, 'get_relevant_documents'):
        # 使用ContextualCompressionRetriever
        final_results = rerank_retriever.get_relevant_documents(query, documents=fused_results)[:top_k]
    else:
        # 降级处理：直接取融合结果的前top_k
        final_results = fused_results[:top_k]

    # 转换为标准格式
    formatted_results = []
    for doc in final_results:
        formatted_results.append({
            "id": doc.metadata.get("id", str(uuid.uuid4())),
            "content": doc.page_content,
            "metadata": {
                "chunk_type": doc.metadata.get("chunk_type", "text"),
                "file_name": doc.metadata.get("file_name", ""),
                "page": doc.metadata.get("page", 0),
                "doc_id": doc.metadata.get("doc_id", "")
            },
            "similarity": 0.8,  # 默认相似度分数
            "model_version": EMBEDDING_MODEL_VERSION,
            "retrieval_info": {
                "weighted_score": 0.8,
                "rerank_score": 0.8,
                "retrieval_method": "hybrid_bm25_vector_rrf"
            }
        })

    return formatted_results


# ===================== 3. 量化LLM加载与生成 =====================
def load_quantized_finetuned_llm(model_path: str, quant_bits: int = 4) -> Tuple[AutoTokenizer, Any]:
    """加载GPTQ量化的微调金融LLM（Qwen2.5-7B）"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"微调LLM模型路径不存在：{model_path}")

    # 加载Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token  # 补全pad token

    # 优先尝试GPTQ量化加载
    try:
        model = GPTQModel.from_quantized(
            model_path,
            bits=quant_bits,
            device_map="auto",
            use_triton=False,
            trust_remote_code=True,
            inject_fused_attention=False
        )
        model.eval()
        mem_usage = model.get_memory_footprint() / (1024 ** 3)
        logger.info(f"✅ 加载GPTQ量化LLM（{quant_bits}bit），显存：{mem_usage:.2f}GB，设备：{model.device}")
        return tokenizer, model
    except Exception as e:
        logger.error(f"❌ GPTQ加载失败，降级为BitsAndBytes：{str(e)}")

    # 降级为BitsAndBytes量化
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_bits == 4,
        load_in_8bit=quant_bits == 8,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoGPTQForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    return tokenizer, model


def generate_with_quantized_llm(
        tokenizer: AutoTokenizer,
        model: Any,
        prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.2
) -> str:
    """使用量化LLM生成内容（适配GPTQ/BitsAndBytes）"""
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=tokenizer.model_max_length - max_new_tokens,
        padding=True
    ).to(model.device)

    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=0.95,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        repetition_penalty=1.1
    )

    with torch.no_grad():
        start_time = time.time()
        outputs = model.generate(**inputs, generation_config=generation_config)
        infer_duration = round((time.time() - start_time) * 1000, 2)

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )
    logger.info(f"✅ LLM生成完成（耗时：{infer_duration}ms，Token数：{len(outputs[0]) - inputs['input_ids'].shape[-1]}）")
    return answer.strip()


# ===================== 4. 自我修正机制 =====================
def self_correct_answer(query: str, answer: str, contexts: List[str], tokenizer, model) -> str:
    """基于上下文校验并修正答案（Self-RAG机制）"""
    check_prompt = PromptTemplate(
        template="""请严格检查以下答案是否完全基于提供的上下文，且不存在虚假信息或未验证的内容：

        问题：{query}
        答案：{answer}
        参考上下文：{contexts}

        检查要点：
        1. 答案中的所有事实性信息是否能在上下文中找到明确依据？
        2. 数据、日期、名称等关键信息是否准确无误？
        3. 是否存在上下文未提及但被添加的额外信息？

        处理方式：
        - 若存在错误或无依据的内容，请修正并保留正确部分
        - 若答案正确且完整，直接返回原答案
        - 若信息不完整，在答案末尾注明缺失的信息点

        修正后的答案：
        """,
        input_variables=["query", "answer", "contexts"]
    )

    formatted_contexts = "\n\n".join([f"上下文片段{i + 1}：{ctx[:500]}..." for i, ctx in enumerate(contexts)])
    prompt = check_prompt.format(query=query, answer=answer, contexts=formatted_contexts)

    # 使用量化LLM进行修正
    corrected_answer = generate_with_quantized_llm(
        tokenizer=tokenizer,
        model=model,
        prompt=prompt,
        max_new_tokens=1024,
        temperature=0.1  # 降低随机性，确保修正严谨
    )

    # 记录修正过程
    if corrected_answer != answer:
        logger.info(f"🔍 答案修正完成（原始长度：{len(answer)}，修正后长度：{len(corrected_answer)}）")
    else:
        logger.info("✅ 答案验证通过，无需修正")

    return corrected_answer


# ===================== 5. LangChain混合检索封装 =====================
class LangChainHybridRetrieverWrapper:
    """向量（Milvus）+关键词（BM25）混合检索，支持动态权重"""

    def __init__(self, embedding_func):
        self.embedding_func = embedding_func
        self.milvus_uri = f"http://{MILVUS_HOST}:{MILVUS_PORT}"
        self.collection_name = "rag_finance_chunks"

        # 初始化Milvus向量存储
        self.vector_store = Chroma(
            embedding_function=embedding_func,
            collection_name=self.collection_name,
            persist_directory="./chroma_db"
        )

        # 初始化BM25检索器（初始空文档）
        self.bm25_retriever = BM25Retriever.from_documents([])
        self.bm25_retriever.k = 20  # 候选结果数

    def update_documents(self, chunks: List[Dict[str, Any]]):
        """同步更新向量库和BM25索引"""
        # 转换为LangChain Document格式
        documents = []
        for chunk in chunks:
            # 初始化retrieval_info字段（避免后续KeyError）
            chunk.setdefault("retrieval_info", {"weighted_score": 0.0, "rerank_score": 0.0})
            doc = Document(
                page_content=chunk["content"],
                metadata={
                    "id": chunk["id"],
                    "chunk_type": chunk["metadata"].get("chunk_type", "text"),
                    "file_name": chunk["metadata"].get("file_name", ""),
                    "page": chunk["metadata"].get("page", 0),
                    "doc_id": chunk["metadata"].get("doc_id", "")
                }
            )
            documents.append(doc)

        # 更新BM25索引
        self.bm25_retriever = BM25Retriever.from_documents(documents)
        self.bm25_retriever.k = 20

        # 更新向量存储
        self.vector_store.add_documents(documents)

    def hybrid_retrieve(self, query: str, question_type: str) -> List[Dict[str, Any]]:
        """执行混合检索"""
        # 多路召回
        bm25_results = self.bm25_retriever.get_relevant_documents(query)
        vector_results = self.vector_store.as_retriever(search_kwargs={"k": 20}).get_relevant_documents(query)

        # RRF融合
        fused_results = rrf_fusion(bm25_results, vector_results)

        # 转换为标准格式
        results = []
        for doc in fused_results[:30]:  # 取前30个结果
            results.append({
                "id": doc.metadata.get("id", str(uuid.uuid4())),
                "content": doc.page_content,
                "metadata": {
                    "chunk_type": doc.metadata.get("chunk_type", "text"),
                    "file_name": doc.metadata.get("file_name", ""),
                    "page": doc.metadata.get("page", 0),
                    "doc_id": doc.metadata.get("doc_id", "")
                },
                "similarity": 0.8,  # 默认相似度分数
                "model_version": EMBEDDING_MODEL_VERSION,
                "retrieval_info": {
                    "weighted_score": 0.8,
                    "rerank_score": 0.0,
                    "retrieval_method": "hybrid_bm25_vector_rrf"
                }
            })
        return results


# ===================== 6. 检索增强模块 =====================
def enhance_type_based_retrieval(query: str, initial_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """基于问题类型优化检索结果排序"""
    query_lower = query.lower()
    chart_keywords = {"趋势图", "柱状图", "折线图", "饼图", "峰值", "走势图", "chart", "graph"}
    has_chart_kw = any(kw in query_lower for kw in chart_keywords)

    # 提取问题中的数字数据（如2023Q3、18.5亿）
    query_numbers = set(re.findall(r"\d+[.,]?\d*(\s*亿|万|%|Q[1-4]|年|月)", query))

    # 打分逻辑：基础分 + 类型分 + 数据匹配分
    scored_results = []
    for res in initial_results:
        chunk_type = res["metadata"].get("chunk_type", "text")
        chunk_content = res["content"].lower()

        # 1. 基础分（复用已有相似度）
        base_score = res.get("similarity", 0.5) if res.get("similarity", 0) > 0 else 0.5

        # 2. 类型分（图表问题优先chart/table）
        type_score = 0.0
        if has_chart_kw:
            type_score = 0.3 if chunk_type == "chart" else 0.1 if chunk_type == "table" else 0.0

        # 3. 数据匹配分（问题与Chunk数据重合度）
        data_score = 0.0
        chunk_numbers = set(re.findall(r"\d+[.,]?\d*(\s*亿|万|%|Q[1-4]|年|月)", chunk_content))
        matched_data = query_numbers & chunk_numbers
        if matched_data:
            data_score = 0.2 * len(matched_data)

        # 总得分（更新到retrieval_info）
        total_score = base_score + type_score + data_score
        res["retrieval_info"]["weighted_score"] = round(total_score, 4)
        scored_results.append((res, total_score))

    # 按总分排序
    scored_results.sort(key=lambda x: x[1], reverse=True)
    return [res for res, score in scored_results]


def extract_table_data(markdown_table: str) -> Dict[str, str]:
    """从结构化标记中提取表格数据（row_key_col_key: value）"""
    table_data = {}
    if not markdown_table or "[STRUCTURED_TABLE_START]" not in markdown_table:
        return table_data

    # 提取表格核心内容
    table_content = markdown_table.split("[STRUCTURED_TABLE_START]")[-1].split("[STRUCTURED_TABLE_END]")[0].strip()
    lines = [line.strip() for line in table_content.split("\n") if line.strip() and not line.startswith("| ---")]

    if len(lines) < 2:  # 至少需要表头+1行数据
        logger.warning("⚠️ 无效表格：行数不足")
        return table_data

    # 解析表头
    header_line = lines[0].strip("|")
    headers = [h.strip() for h in header_line.split("|") if h.strip()]
    if not headers:
        logger.warning("⚠️ 无法提取表格表头")
        return table_data

    # 解析数据行
    for row_idx, line in enumerate(lines[1:], 1):
        row_line = line.strip("|")
        row_cells = [c.strip() for c in row_line.split("|") if c.strip()]
        # 补齐单元格（避免列数不匹配）
        row_cells = row_cells + [""] * (len(headers) - len(row_cells)) if len(row_cells) < len(headers) else row_cells[
            :len(headers)]

        row_title = row_cells[0] if row_cells[0] else f"行_{row_idx}"
        for col_idx, (header, cell) in enumerate(zip(headers, row_cells)):
            if not cell:
                continue
            key = f"{row_title}_{header}" if header else f"{row_title}_列_{col_idx}"
            table_data[key] = cell

    logger.debug(f"📊 提取表格数据 {len(table_data)} 项")
    return table_data


def table_cell_retrieval(query: str, table_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """表格单元格级精准检索"""
    if not table_chunks:
        return []

    # 1. 解析表格查询（LLM优先，规则降级）
    try:
        from langchain.llms import OpenAI as LangChainOpenAI
        llm = LangChainOpenAI(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model="gpt-3.5-turbo-instruct",
            temperature=0.1
        )
        parse_chain = LLMChain(
            llm=llm,
            prompt=PromptTemplate(
                template="""解析表格查询为行/列关键词：
查询：{query}
{format_instructions}
行关键词：时间/地区/产品等维度；列关键词：指标（如净利润、营收）""",
                input_variables=["query"],
                partial_variables={"format_instructions": table_parser.get_format_instructions()}
            ),
            output_parser=table_parser
        )
        table_query = parse_chain.run(query=query)
        logger.info(f"📊 解析表格查询：行={table_query.row_keywords}, 列={table_query.col_keywords}")
    except Exception as e:
        logger.warning(f"⚠️ LLM解析失败，使用规则匹配：{str(e)}")
        # 规则降级：提取时间/地区（行）和指标（列）
        row_keywords = re.findall(r"(202\dQ[1-4]|202\d年|华东|华北|华南|产品[A-Z])", query)
        col_keywords = re.findall(r"(净利润|营收|毛利率|增长率|成本)", query)
        table_query = TableQuery(row_keywords=row_keywords, col_keywords=col_keywords, aggregation=None)

    # 2. 匹配表格单元格
    cell_results = []
    for chunk in table_chunks:
        table_data = extract_table_data(chunk["content"])
        if not table_data:
            continue

        matched_cells = {}
        for key, value in table_data.items():
            if "_" not in key:
                continue
            row_key, col_key = key.split("_", 1)
            # 模糊匹配行/列关键词
            row_match = any(kw in row_key for kw in table_query.row_keywords) if table_query.row_keywords else True
            col_match = any(kw in col_key for kw in table_query.col_keywords) if table_query.col_keywords else True

            if row_match and col_match:
                matched_cells[key] = value

        if matched_cells:
            cell_results.append({
                "chunk_id": chunk["id"],
                "table_info": {
                    "file_name": chunk["metadata"]["file_name"],
                    "page": chunk["metadata"]["page"]
                },
                "matched_cells": matched_cells,
                "confidence": round(len(matched_cells) / len(table_data), 4) if table_data else 0.0
            })

    # 按匹配置信度排序
    cell_results.sort(key=lambda x: x["confidence"], reverse=True)
    return cell_results


def classify_question_type(query: str) -> str:
    """精准分类问题类型（text/table/chart）"""
    query_lower = query.lower()
    chart_kw = {"图", "图表", "趋势图", "柱状图", "折线图", "饼图", "chart", "graph"}
    table_kw = {"表", "表格", "行", "列", "单元格", "table", "row", "column"}

    if any(kw in query_lower for kw in chart_kw):
        return "chart"
    elif any(kw in query_lower for kw in table_kw):
        return "table"
    else:
        return "text"


def rerank_results(query: str, results: List[Dict[str, Any]], reranker) -> List[Dict[str, Any]]:
    """使用BGE-Reranker重排结果，融合类型匹配分"""
    if not results or not reranker:
        return results

    # 准备重排输入（问题+Chunk类型+内容）
    rerank_pairs = []
    for res in results:
        chunk_type = res["metadata"].get("chunk_type", "text")
        # 截断长文本避免OOM
        content_truncated = res["content"][:500] if len(res["content"]) > 500 else res["content"]
        rerank_text = f"类型：{chunk_type}\n内容：{content_truncated}"
        rerank_pairs.append((query, rerank_text))

    # 重排模型推理
    scores = reranker.compute_score(rerank_pairs)
    max_score = max(scores) if scores else 1.0
    normalized_scores = [s / max_score for s in scores]  # 归一化到0-1

    # 计算类型匹配分（与问题类型匹配度）
    question_type = classify_question_type(query)
    type_bonuses = []
    for res in results:
        chunk_type = res["metadata"].get("chunk_type", "text")
        if chunk_type == question_type:
            type_bonuses.append(0.3)  # 完全匹配
        elif (question_type in ["table", "chart"]) and (chunk_type in ["table", "chart"]):
            type_bonuses.append(0.1)  # 结构化类型互匹配
        else:
            type_bonuses.append(0.0)

    # 最终得分 = 重排分*0.7 + 类型分*0.3
    final_scores = [
        round((norm_score * 0.7) + (bonus * 0.3), 4)
        for norm_score, bonus in zip(normalized_scores, type_bonuses)
    ]

    # 排序并更新retrieval_info
    reranked = sorted(zip(results, final_scores), key=lambda x: x[1], reverse=True)
    final_results = []
    for res, score in reranked:
        res["retrieval_info"]["rerank_score"] = score
        res["retrieval_info"]["question_type"] = question_type
        final_results.append(res)

    logger.info(f"✅ 重排完成（{len(final_results)}项，最高得分：{max(final_scores)}）")
    return final_results


# ===================== 7. 子问题分解与验证 =====================
def split_question_with_llm(query: str, doc_ids: List[str], llm_tokenizer, llm_model) -> List[SubQuestion]:
    """使用量化LLM分解复杂问题为结构化子问题"""
    subq_prompt = PromptTemplate(
        template="""作为金融领域专家，分解复杂问题为子问题：
1. 每个子问题标注类型（text/table/chart）
2. 指定所需文档ID（从{doc_ids}中选择）
3. 标注子问题依赖关系（无依赖填None）

复杂问题：{query}
{format_instructions}

示例输出：
[
    {{
        "sub_question": "2023Q3营收是多少？",
        "question_type": "table",
        "required_docs": ["doc_123"],
        "dependency": None
    }},
    {{
        "sub_question": "2023Q3营收同比增长率？",
        "question_type": "table",
        "required_docs": ["doc_123"],
        "dependency": "子问题1"
    }}
]""",
        input_variables=["query", "doc_ids"],
        partial_variables={"format_instructions": subq_parser.get_format_instructions()}
    )

    # 生成子问题
    prompt = subq_prompt.format(query=query, doc_ids=doc_ids)
    subq_str = generate_with_quantized_llm(llm_tokenizer, llm_model, prompt, max_new_tokens=512)

    # 解析子问题（兼容JSON格式）
    try:
        # 提取JSON列表片段
        json_start = subq_str.find("[")
        json_end = subq_str.rfind("]") + 1
        if json_start == -1 or json_end == 0:
            raise ValueError("未找到子问题JSON列表")
        subq_list = json.loads(subq_str[json_start:json_end])
        return [SubQuestion(**item) for item in subq_list]
    except Exception as e:
        logger.error(f"❌ 子问题解析失败：{str(e)}，返回原始问题")
        # 降级：原始问题作为单个子问题
        return [SubQuestion(
            sub_question=query,
            question_type=classify_question_type(query),
            required_docs=doc_ids[:3],  # 取前3个文档
            dependency=None
        )]


def extract_core_keywords(text: str, top_n: int = 5) -> List[str]:
    """提取文本核心关键词（TF-IDF实现）"""
    if not text.strip() or not TFIDF_AVAILABLE:
        return text.split()[:top_n] if text.strip() else []

    # 区分中英文设置停用词
    try:
        has_chinese = any('\u4e00' <= c <= '\u9fff' for c in text)
        stop_words = None if has_chinese else "english"
    except:
        stop_words = None

    # TF-IDF计算
    vectorizer = TfidfVectorizer(stop_words=stop_words)
    tfidf_matrix = vectorizer.fit_transform([text])
    feature_names = vectorizer.get_feature_names_out()
    tfidf_scores = tfidf_matrix.toarray()[0]

    # 取Top-N关键词
    top_indices = tfidf_scores.argsort()[-top_n:][::-1]
    return [feature_names[i] for i in top_indices if tfidf_scores[i] > 0]


def validate_subquestion_completeness(original_query: str, subquestions: List[SubQuestion],
                                      docs: List[Dict[str, Any]]) -> Tuple[List[SubQuestion], bool]:
    """验证子问题是否覆盖原始问题所有信息点"""
    # 1. 提取原始问题信息点（关键词+数值）
    original_entities = extract_core_keywords(original_query, top_n=10)
    numeric_info = re.findall(r"(202\dQ[1-4]|202\d年|[\d.]+亿|[\d.]+%|净利润|营收|毛利率)", original_query)
    original_info = set(original_entities + numeric_info)
    logger.info(f"🔍 原始问题信息点：{original_info}")

    # 2. 提取子问题覆盖的信息点
    covered_info = set()
    for subq in subquestions:
        subq_entities = extract_core_keywords(subq.sub_question, top_n=5)
        subq_numeric = re.findall(r"(202\dQ[1-4]|202\d年|[\d.]+亿|[\d.]+%|净利润|营收|毛利率)", subq.sub_question)
        covered_info.update(subq_entities + subq_numeric)

    # 3. 补充缺失信息点对应的子问题
    missing_info = original_info - covered_info
    is_complete = len(missing_info) == 0

    if not is_complete:
        logger.warning(f"⚠️ 子问题缺失信息点：{missing_info}，自动补充")
        supplement_subq = SubQuestion(
            sub_question=f"补充：{', '.join(missing_info)}的相关数据与分析",
            question_type=classify_question_type(original_query),
            required_docs=[doc["metadata"]["doc_id"] for doc in docs[:2]],  # 关联前2个文档
            dependency=None
        )
        subquestions.append(supplement_subq)
        logger.info(f"✅ 补充子问题：{supplement_subq.sub_question}")

    return subquestions, is_complete


# ===================== 8. 多轮意图修正 =====================
def correct_query_intention(query: str, initial_results: List[Dict[str, Any]], llm_tokenizer, llm_model) -> Tuple[
    str, bool]:
    """当检索相关性低时，修正用户查询意图"""
    # 计算平均权重得分（修复KeyError：确保字段存在）
    valid_scores = [res["retrieval_info"]["weighted_score"] for res in initial_results if
                    "weighted_score" in res["retrieval_info"]]
    avg_score = np.mean(valid_scores) if valid_scores else 0.0

    if avg_score >= 0.3:  # 得分达标，无需修正
        return query, False

    logger.warning(f"⚠️ 检索相关性低（平均得分：{avg_score:.3f}），启动意图修正")

    # 构建修正Prompt（包含检索反馈）
    correction_prompt = PromptTemplate(
        template="""用户原始查询：{query}
低相关性检索结果反馈：
{feedback}

任务：
1. 分析意图错误（如图表/表格混淆、术语不规范、上下文缺失）
2. 生成修正后查询，要求：
   - 明确问题类型（text/table/chart）
   - 使用金融标准术语
   - 补充必要上下文（如时间/业务线）

仅输出修正后的查询文本，无需额外说明。""",
        input_variables=["query", "feedback"]
    )

    # 准备检索反馈（取前3个结果片段）
    feedback = []
    for res in initial_results[:3]:
        chunk_type = res["metadata"].get("chunk_type", "text")
        content_snippet = res["content"][:100] + "..." if len(res["content"]) > 100 else res["content"]
        feedback.append(f"- 类型：{chunk_type}，内容：{content_snippet}")
    feedback_str = "\n".join(feedback)

    # 生成修正查询
    prompt = correction_prompt.format(query=query, feedback=feedback_str)
    corrected_query = generate_with_quantized_llm(llm_tokenizer, llm_model, prompt, max_new_tokens=200).strip()

    logger.info(f"✅ 意图修正：{query} → {corrected_query}")
    return corrected_query, True


# ===================== 9. 核心工具类 =====================
class AuditLogManager:
    """审计日志管理器（Redis+内存双备份）"""

    def __init__(self):
        self.embedding_version = EMBEDDING_MODEL_VERSION
        try:
            self.redis_client = redis.Redis(
                host=os.getenv("REDIS_HOST", "localhost"),
                port=int(os.getenv("REDIS_PORT", 6379)),
                db=int(os.getenv("REDIS_DB", 2)),
                decode_responses=True
            )
            self.redis_client.ping()
            self.use_redis = True
            logger.info("✅ 审计日志：Redis连接成功")
        except Exception as e:
            self.use_redis = False
            self.memory_logs = {}
            logger.warning(f"⚠️ 审计日志：Redis连接失败，使用内存模式：{str(e)}")

    def create_pre_log(self, question: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """创建初始日志（未完成状态）"""
        log_id = uuid.uuid4().hex
        log_data = {
            "log_id": log_id,
            "question": question,
            "status": "processing",
            "timestamp": time.time(),
            "create_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metadata": metadata or {}
        }

        # 存储日志
        key = f"audit:{self.embedding_version}:{log_id}"
        if self.use_redis:
            self.redis_client.setex(key, 86400 * 7, json.dumps(log_data, ensure_ascii=False))  # 保留7天
        else:
            self.memory_logs[key] = (log_data, time.time() + 86400 * 7)

        return log_id

    def update_log(self, log_id: str, **kwargs) -> bool:
        """更新日志内容（如添加答案、检索结果）"""
        key = f"audit:{self.embedding_version}:{log_id}"
        log_data = None

        # 读取现有日志
        if self.use_redis:
            log_str = self.redis_client.get(key)
            if not log_str:
                logger.error(f"❌ 日志不存在：{log_id}")
                return False
            log_data = json.loads(log_str)
        else:
            log_entry = self.memory_logs.get(key)
            if not log_entry or time.time() > log_entry[1]:
                logger.error(f"❌ 日志不存在或已过期：{log_id}")
                return False
            log_data = log_entry[0]

        # 更新日志字段
        log_data.update({
            "status": kwargs.get("status", "completed"),
            "complete_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "process_duration": round(time.time() - log_data["timestamp"], 3), **kwargs
        })

        # 保存更新后日志
        if self.use_redis:
            self.redis_client.setex(key, 86400 * 7, json.dumps(log_data, ensure_ascii=False))
        else:
            self.memory_logs[key] = (log_data, time.time() + 86400 * 7)

        return True


class MilvusVectorStore:
    """原生Milvus向量库（兼容历史代码，支持版本化存储）"""

    def __init__(self, collection_name: str = "rag_finance_chunks", dim: int = 1536):
        self.collection_name = collection_name
        self.dim = dim  # BGE-M3向量维度为1536
        self.collection = None
        self._connect()
        self._create_collection()
        self._load_versions()

    def _connect(self):
        """连接Milvus服务"""
        if not MILVUS_AVAILABLE:
            self.collection = None
            self.memory_mode = True
            self.memory_chunks = []
            self.memory_embeddings = []
            self.memory_versions = []
            logger.warning("⚠️ Milvus不可用，启用内存向量存储")
            return

        try:
            connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
            self.memory_mode = False
            logger.info(f"✅ 连接Milvus：{MILVUS_HOST}:{MILVUS_PORT}")
        except Exception as e:
            self.memory_mode = True
            self.memory_chunks = []
            self.memory_embeddings = []
            self.memory_versions = []
            logger.warning(f"⚠️ Milvus连接失败，启用内存模式：{str(e)}")

    def _create_collection(self):
        """创建带版本字段的集合"""
        if self.memory_mode or not MILVUS_AVAILABLE:
            return

        if utility.has_collection(self.collection_name, using="default"):
            self.collection = Collection(name=self.collection_name, using="default")
            # 检查版本字段是否存在
            schema = self.collection.schema
            if not any(f.name == "embedding_model_version" for f in schema.fields):
                logger.warning("⚠️ 集合缺少版本字段，正在添加...")
                self.collection.add_field(
                    FieldSchema(name="embedding_model_version", dtype=DataType.VARCHAR, max_length=64,
                                default_value="unknown")
                )
            logger.info(f"✅ 加载现有Milvus集合：{self.collection_name}")
            return

        # 创建新集合
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dim),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=4096),
            FieldSchema(name="metadata", dtype=DataType.JSON),
            FieldSchema(name="embedding_model_version", dtype=DataType.VARCHAR, max_length=64)
        ]
        schema = CollectionSchema(fields=fields, description="金融RAG向量集合（带版本）")
        self.collection = Collection(name=self.collection_name, schema=schema, using="default")

        # 创建索引（IVF_HNSW适合大规模数据）
        index_params = {
            "index_type": "IVF_HNSW",
            "metric_type": "IP",  # 内积（BGE-M3推荐）
            "params": {"nlist": 2048, "M": 8, "efConstruction": 64}
        }
        self.collection.create_index(field_name="embedding", index_params=index_params)
        self.collection.load()
        logger.info(f"✅ 创建Milvus集合：{self.collection_name}")

    def _load_versions(self):
        """加载所有可用模型版本"""
        self.available_versions = set()
        if self.memory_mode:
            self.available_versions = set(self.memory_versions)
            return

        try:
            res = self.collection.query(expr="1==1", output_fields=["embedding_model_version"], limit=0)
            self.available_versions = {item["embedding_model_version"] for item in res if
                                       item["embedding_model_version"]}
            logger.info(f"✅ 加载可用模型版本：{sorted(self.available_versions)}")
        except Exception as e:
            logger.warning(f"⚠️ 加载版本失败：{str(e)}")
            self.available_versions = set()

    def add_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]], model_version: str):
        """批量添加Chunk到向量库（带版本绑定）"""
        if not model_version:
            raise ValueError("必须指定模型版本")

        # 内存模式处理
        if self.memory_mode:
            self.memory_chunks.extend(chunks)
            self.memory_embeddings.extend(embeddings)
            self.memory_versions.extend([model_version] * len(chunks))
            self.available_versions.add(model_version)
            logger.info(f"⚠️ 内存模式：添加 {len(chunks)} 个Chunk（版本：{model_version}）")
            return

        # Milvus模式处理
        data = []
        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            chunk_id = chunk.get("id", f"chunk_{uuid.uuid4().hex[:16]}")
            # 确保content长度不超过Milvus VARCHAR限制（4096）
            content = chunk["content"][:4095] if len(chunk["content"]) > 4095 else chunk["content"]
            data.append([
                chunk_id,
                emb,
                content,
                chunk["metadata"],
                model_version
            ])

        # 批量插入
        insert_res = self.collection.insert(data=data, using="default")
        self.collection.flush()
        self.available_versions.add(model_version)
        logger.info(
            f"✅ Milvus插入 {len(insert_res.primary_keys)} 个Chunk（版本：{model_version}，总数量：{self.collection.num_entities}）")

    def search(self, query_emb: List[float], model_version: str, top_k: int = 5) -> Tuple[List[Dict[str, Any]], bool]:
        """按模型版本检索向量"""
        start_time = time.time()
        version_matched = model_version in self.available_versions

        # 版本不匹配时的降级处理
        if not version_matched:
            logger.warning(f"⚠️ 版本{model_version}不存在，返回全版本结果")

        # 内存模式检索（暴力余弦相似度）
        if self.memory_mode:
            # 筛选指定版本的Chunk
            if version_matched:
                version_indices = [i for i, v in enumerate(self.memory_versions) if v == model_version]
                filtered_emb = [self.memory_embeddings[i] for i in version_indices]
                filtered_chunks = [self.memory_chunks[i] for i in version_indices]
            else:
                filtered_emb = self.memory_embeddings
                filtered_chunks = self.memory_chunks

            if not filtered_emb:
                return [], version_matched

            # 计算余弦相似度
            query_emb_np = np.array(query_emb)
            emb_np = np.array(filtered_emb)
            norms = np.linalg.norm(emb_np, axis=1)
            query_norm = np.linalg.norm(query_emb_np)
            # 避免除零错误
            valid_norms = norms > 1e-8
            similarities = np.zeros(len(emb_np))
            similarities[valid_norms] = (emb_np[valid_norms] @ query_emb_np) / (norms[valid_norms] * query_norm)

            # 取Top-K结果
            top_indices = similarities.argsort()[::-1][:top_k]
            results = []
            for idx in top_indices:
                chunk = filtered_chunks[idx]
                results.append({
                    "id": chunk.get("id", f"memory_chunk_{idx}"),
                    "content": chunk["content"],
                    "metadata": chunk["metadata"],
                    "similarity": round(similarities[idx], 4),
                    "model_version": self.memory_versions[idx] if version_matched else self.memory_versions[idx],
                    "retrieval_info": {"weighted_score": 0.5, "rerank_score": 0.0}  # 初始化字段
                })

            logger.info(
                f"⚠️ 内存检索完成（耗时：{round((time.time() - start_time) * 1000, 2)}ms，版本匹配：{version_matched}）")
            return results, version_matched

        # Milvus模式检索
        search_params = {"metric_type": "IP", "params": {"nprobe": 32}}  # nprobe平衡速度与精度
        expr = f'embedding_model_version == "{model_version}"' if version_matched else "1==1"

        search_res = self.collection.search(
            data=[query_emb],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["content", "metadata", "embedding_model_version"],
            using="default"
        )

        # 格式化结果
        results = []
        for hits in search_res:
            for hit in hits:
                results.append({
                    "id": hit.id,
                    "content": hit.entity.get("content", ""),
                    "metadata": hit.entity.get("metadata", {}),
                    "similarity": round(hit.score, 4),
                    "model_version": hit.entity.get("embedding_model_version", "unknown"),
                    "retrieval_info": {"weighted_score": round(hit.score, 4), "rerank_score": 0.0}  # 初始化字段
                })

        logger.info(
            f"✅ Milvus检索完成（耗时：{round((time.time() - start_time) * 1000, 2)}ms，版本匹配：{version_matched}）")
        return results, version_matched


# ===================== 10. 主检索与生成流程 =====================
async def enhanced_rag_pipeline(
        query: str,
        vector_store: MilvusVectorStore,
        all_chunks: List[Dict[str, Any]],
        llm_tokenizer,
        llm_model,
        reranker,
        top_k: int = 5
) -> Tuple[str, List[Dict[str, Any]], List[SubQuestion], Dict[str, Any]]:
    """增强版RAG完整流程（检索+生成+自我修正）"""
    # 初始化审计信息
    audit_info = {
        "query": query,
        "question_type": "",
        "subquestion_count": 0,
        "subquestion_complete": False,
        "intention_corrected": False,
        "corrected_query": "",
        "retrieval_steps": [],
        "table_cell_results": [],
        "self_correction": False  # 新增：记录是否进行了自我修正
    }

    # 步骤1：问题分类与子问题分解
    question_type = classify_question_type(query)
    audit_info["question_type"] = question_type
    audit_info["retrieval_steps"].append("问题分类完成")

    # 提取文档ID列表（用于子问题）
    doc_ids = list({chunk["metadata"]["doc_id"] for chunk in all_chunks[:20]})  # 去重取前20个
    # 分解子问题
    subquestions = split_question_with_llm(query, doc_ids, llm_tokenizer, llm_model)
    audit_info["subquestion_count"] = len(subquestions)
    audit_info["retrieval_steps"].append(f"子问题分解完成（{len(subquestions)}个）")

    # 步骤2：子问题完整性验证
    subquestions, is_complete = validate_subquestion_completeness(query, subquestions, all_chunks)
    audit_info["subquestion_complete"] = is_complete
    audit_info["subquestion_count"] = len(subquestions)
    audit_info["retrieval_steps"].append(f"子问题验证完成（完整性：{is_complete}）")

    # 步骤3：混合检索（BM25 + 向量 + RRF融合）
    embedding_config = {
        "type": "local",
        "path": "./bge-m3",
        "model": "bge-m3",
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }

    # 使用混合检索框架
    initial_results = hybrid_retrieval_with_rerank(
        query, all_chunks,
        lambda x: get_text_embedding_with_entities(x, embedding_config)[0],
        top_k=20  # 获取更多候选结果用于后续处理
    )
    audit_info["retrieval_steps"].append("混合检索完成（BM25+向量+RRF融合）")

    # 步骤4：类型匹配优化
    type_enhanced_results = enhance_type_based_retrieval(query, initial_results)
    audit_info["retrieval_steps"].append("类型匹配优化完成")

    # 步骤5：表格单元格检索（仅表格类型问题）
    if question_type == "table":
        table_chunks = [res for res in type_enhanced_results if res["metadata"]["chunk_type"] == "table"]
        if table_chunks:
            cell_results = table_cell_retrieval(query, table_chunks)
            audit_info["table_cell_results"] = cell_results
            audit_info["retrieval_steps"].append(f"表格单元格检索完成（{len(cell_results)}个匹配）")

    # 步骤6：结果重排
    reranked_results = rerank_results(query, type_enhanced_results[:top_k * 2], reranker)  # 取2倍候选重排
    audit_info["retrieval_steps"].append("结果重排完成")

    # 步骤7：多轮意图修正（必要时）
    valid_rerank_scores = [res["retrieval_info"]["rerank_score"] for res in reranked_results if
                           "rerank_score" in res["retrieval_info"]]
    avg_rerank_score = np.mean(valid_rerank_scores) if valid_rerank_scores else 0.0

    if avg_rerank_score < 0.3:
        corrected_query, is_corrected = correct_query_intention(query, reranked_results, llm_tokenizer, llm_model)
        if is_corrected:
            # 用修正后的查询重新检索
            audit_info["intention_corrected"] = True
            audit_info["corrected_query"] = corrected_query
            # 重新执行检索流程
            corrected_results = hybrid_retrieval_with_rerank(
                corrected_query, all_chunks,
                lambda x: get_text_embedding_with_entities(x, embedding_config)[0],
                top_k=20
            )
            corrected_results = enhance_type_based_retrieval(corrected_query, corrected_results)
            reranked_results = rerank_results(corrected_query, corrected_results[:top_k * 2], reranker)
            audit_info["retrieval_steps"].append("意图修正与二次检索完成")

    # 步骤8：筛选最终Top-K结果
    final_results = reranked_results[:top_k]
    audit_info["retrieval_steps"].append(f"检索完成（返回Top-{top_k}结果）")

    # 步骤9：生成初始答案
    context_texts = [res["content"] for res in final_results]
    context_str = "\n\n".join([f"参考文档{i + 1}：{ctx}" for i, ctx in enumerate(context_texts)])

    prompt_template = PromptTemplate(
        template="""基于以下参考文档，回答用户问题：

        问题：{query}
        参考文档：{context}

        要求：
        1. 答案必须完全基于参考文档，不添加外部知识
        2. 金融数据需保留精确数值和单位（如"净利润15.6亿元"）
        3. 结构化内容（表格/图表）需用自然语言清晰描述
        4. 长度控制在300字以内

        回答：
        """,
        input_variables=["query", "context"]
    )

    final_query = audit_info["corrected_query"] if audit_info["intention_corrected"] else query
    prompt = prompt_template.format(query=final_query, context=context_str)
    initial_answer = generate_with_quantized_llm(llm_tokenizer, llm_model, prompt)
    audit_info["retrieval_steps"].append("初始答案生成完成")

    # 步骤10：自我修正答案
    corrected_answer = self_correct_answer(
        query=final_query,
        answer=initial_answer,
        contexts=context_texts,
        tokenizer=llm_tokenizer,
        model=llm_model
    )
    audit_info["self_correction"] = (corrected_answer != initial_answer)
    audit_info["retrieval_steps"].append("答案自我修正完成")

    return corrected_answer, final_results, subquestions, audit_info


# ===================== 11. 测试入口 =====================
if __name__ == "__main__":
    # 配置日志格式
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <6}</level> | <cyan>{module}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO"
    )

    logger.info("=" * 80)
    logger.info("=== 增强版金融RAG检索系统 测试启动 ===")
    logger.info("=" * 80)

    # 1. 加载核心模型
    try:
        # 加载量化LLM
        llm_tokenizer, llm_model = load_quantized_finetuned_llm(
            model_path=FINETUNED_LLM_PATH,
            quant_bits=GPTQ_QUANT_BITS
        )
    except Exception as e:
        logger.error(f"❌ LLM加载失败，测试终止：{str(e)}")
        sys.exit(1)

    try:
        # 加载重排模型（FP16加速）
        reranker = FlagReranker(RERANKER_MODEL_PATH, use_fp16=torch.cuda.is_available())
        logger.info(f"✅ 重排模型加载完成：{RERANKER_MODEL_PATH}（FP16：{torch.cuda.is_available()}）")
    except Exception as e:
        logger.warning(f"⚠️ 重排模型加载失败，跳过重排：{str(e)}")
        reranker = None

    # 2. 初始化向量库
    vector_store = MilvusVectorStore(collection_name="rag_finance_chunks", dim=1536)

    # 3. 生成模拟测试数据（10个混合类型Chunk）
    test_chunks = []
    for i in range(10):
        chunk_type = random.choice(["text", "table", "chart"])
        doc_id = f"doc_test_{i % 3 + 1}"  # 模拟3个文档
        file_name = f"金融报告_{doc_id}.pdf"
        page = i % 5 + 1  # 模拟5页内内容

        if chunk_type == "table":
            # 模拟季度财务表格
            content = "[STRUCTURED_TABLE_START]\n| 季度 | 净利润（亿元） | 营收（亿元） | 毛利率 |\n| --- | --- | --- | --- |\n"
            quarters = ["2023Q1", "2023Q2", "2023Q3", "2023Q4"]
            for q in quarters:
                net_profit = round(random.uniform(10, 30), 1)
                revenue = round(random.uniform(80, 150), 1)
                margin = f"{round(random.uniform(20, 40), 1)}%"
                content += f"| {q} | {net_profit} | {revenue} | {margin} |\n"
            content += "[STRUCTURED_TABLE_END]"

        elif chunk_type == "chart":
            # 模拟营收趋势图描述
            trend = random.choice(["增长", "下降", "平稳"])
            peak_q = random.choice(["Q2", "Q3"])
            peak_val = round(random.uniform(120, 180), 1)
            content = f"[IMAGE_DESCRIPTION_START]\n2023年营收趋势图（柱状图）：Q1 {round(peak_val * 0.8, 1)}亿，Q2 {round(peak_val * 0.9, 1)}亿，{peak_q} {peak_val}亿（峰值），Q4 {round(peak_val * 0.95, 1)}亿。整体{trend}，{peak_q}同比增长{round(random.uniform(10, 30), 1)}%。[IMAGE_DESCRIPTION_END]"

        else:
            # 模拟文本段落
            business_lines = ["云计算", "消费金融", "零售电商"]
            line = random.choice(business_lines)
            content = f"2023年{line}业务：营收{round(random.uniform(50, 200), 1)}亿元（同比+{round(random.uniform(8, 40), 1)}%），净利润{round(random.uniform(8, 30), 1)}亿元，净利率{round(random.uniform(10, 25), 1)}%。驱动因素：1）用户规模{round(random.uniform(5000, 20000), 0)}万；2）{random.choice(['AI赋能', '跨境业务'])}贡献显著。"

        test_chunks.append({
            "id": f"chunk_test_{i}",
            "content": content,
            "metadata": {
                "chunk_type": chunk_type,
                "file_name": file_name,
                "page": page,
                "doc_id": doc_id,
                "block_types": [chunk_type],
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
            },
            "retrieval_info": {"weighted_score": 0.5, "rerank_score": 0.0}  # 初始化字段
        })

    # 4. 生成测试数据嵌入并插入向量库
    embedding_config = {
        "type": "local",
        "path": "./bge-m3",
        "model": "bge-m3",
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }
    chunk_contents = [chunk["content"] for chunk in test_chunks]
    embeddings, entities = get_text_embedding_with_entities(chunk_contents, embedding_config, lang="auto")

    # 补充实体信息到Chunk
    for i, chunk in enumerate(test_chunks):
        chunk["metadata"]["entities"] = entities[i]

    # 插入向量库
    vector_store.add_chunks(test_chunks, embeddings, model_version=EMBEDDING_MODEL_VERSION)

    # 5. 执行测试检索与生成
    test_query = "2023年Q2的净利润和营收是多少？对比Q1的增长率，用表格数据说明"
    logger.info(f"\n📝 测试查询：{test_query}")

    # 运行异步主流程
    loop = asyncio.get_event_loop()
    final_answer, final_results, subquestions, audit_info = loop.run_until_complete(
        enhanced_rag_pipeline(
            query=test_query,
            vector_store=vector_store,
            all_chunks=test_chunks,
            llm_tokenizer=llm_tokenizer,
            llm_model=llm_model,
            reranker=reranker,
            top_k=3
        )
    )

    # 6. 输出测试结果
    logger.info("\n" + "=" * 80)
    logger.info("=== 测试结果输出 ===")
    logger.info("=" * 80)

    # 6.1 最终答案
    logger.info(f"\n1. 最终答案：\n{final_answer}")

    # 6.2 审计信息
    logger.info(f"\n2. 审计信息：")
    for k, v in audit_info.items():
        if isinstance(v, list) and len(v) > 0 and isinstance(v[0], dict):
            logger.info(f"   {k}: {len(v)}项")
        else:
            logger.info(f"   {k}: {v}")

    # 6.3 子问题列表
    logger.info(f"\n3. 子问题列表：")
    for i, subq in enumerate(subquestions, 1):
        logger.info(f"   {i}. 问题：{subq.sub_question}")
        logger.info(f"      类型：{subq.question_type} | 依赖：{subq.dependency or '无'} | 文档：{subq.required_docs}")

    # 6.4 最终检索结果
    logger.info(f"\n4. 最终检索结果（Top-3）：")
    for i, res in enumerate(final_results, 1):
        logger.info(
            f"   {i}. Chunk ID：{res['id']} | 类型：{res['metadata']['chunk_type']} | 得分：{res['retrieval_info']['rerank_score']}")
        logger.info(f"      来源：{res['metadata']['file_name']}（第{res['metadata']['page']}页）")
        logger.info(f"      内容：{res['content'][:150]}...\n")

    # 6.5 表格单元格匹配结果
    if audit_info["table_cell_results"]:
        logger.info(f"\n5. 表格单元格匹配结果：")
        for cell_res in audit_info["table_cell_results"]:
            logger.info(f"   表格来源：{cell_res['table_info']['file_name']}（第{cell_res['table_info']['page']}页）")
            logger.info(f"   匹配单元格：{json.dumps(cell_res['matched_cells'], ensure_ascii=False)}")
            logger.info(f"   置信度：{cell_res['confidence']:.4f}\n")

    logger.info("=" * 80)
    logger.info("=== 测试完成 ===")
    logger.info("=" * 80)