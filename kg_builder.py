import re
import json
import logging
from typing import List, Dict, Tuple, Optional
from loguru import logger
from langchain.graphs import Neo4jGraph
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from tqdm import tqdm

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("finance_kg_builder")


# ===================== 数据模型定义 =====================
class FinancialRelation(BaseModel):
    """金融实体关系模型"""
    entity1: str = Field(description="主体实体（如公司名称）")
    entity1_type: str = Field(description="主体实体类型（company/indicator/year/region）")
    entity2: str = Field(description="客体实体（如指标名称）")
    entity2_type: str = Field(description="客体实体类型（company/indicator/year/region）")
    relation: str = Field(description="实体间关系（如HAS_INDICATOR/COMPARED_WITH）")
    value: str = Field(description="关系数值（如具体金额、百分比）")
    source: str = Field(description="来源文档ID及页码")


class RelationList(BaseModel):
    """关系列表容器"""
    relations: List[FinancialRelation] = Field(description="从文本中抽取的实体关系列表")


# 初始化解析器
relation_parser = PydanticOutputParser(pydantic_object=RelationList)


# ===================== 知识图谱构建器 =====================
class FinanceKnowledgeGraphBuilder:
    def __init__(self, neo4j_url: str = "bolt://localhost:7687",
                 neo4j_username: str = "neo4j",
                 neo4j_password: str = "password"):
        """初始化金融知识图谱构建器"""
        self.graph = Neo4jGraph(
            url=neo4j_url,
            username=neo4j_username,
            password=neo4j_password
        )
        self.llm = None  # 外部传入的LLM模型
        self._init_graph_schema()
        logger.info("金融知识图谱构建器初始化完成")

    def _init_graph_schema(self):
        """初始化图谱 schema（定义节点标签和关系类型）"""
        # 创建约束确保实体唯一性
        self.graph.query("""
            CREATE CONSTRAINT IF NOT EXISTS FOR (c:Company) REQUIRE c.name IS UNIQUE;
            CREATE CONSTRAINT IF NOT EXISTS FOR (i:Indicator) REQUIRE i.name IS UNIQUE;
            CREATE CONSTRAINT IF NOT EXISTS FOR (y:Year) REQUIRE y.value IS UNIQUE;
            CREATE CONSTRAINT IF NOT EXISTS FOR (r:Region) REQUIRE r.name IS UNIQUE;
        """)
        logger.info("图谱schema初始化完成（包含唯一性约束）")

    def set_llm(self, llm):
        """设置用于实体关系抽取的LLM模型"""
        self.llm = llm
        logger.info("LLM模型已绑定到知识图谱构建器")

    def extract_relations(self, text: str, source: str) -> List[FinancialRelation]:
        """从文本中抽取金融实体关系"""
        if not self.llm:
            raise ValueError("请先通过set_llm方法设置LLM模型")

        # 定义实体关系抽取提示模板
        prompt = PromptTemplate(
            template="""你是金融领域的实体关系抽取专家，请从以下文本中抽取实体和关系。
            实体类型包括：
            - Company（公司，如阿里巴巴、腾讯）
            - Indicator（指标，如净利润、营业收入、毛利率）
            - Year（年份/季度，如2023年、2024Q1）
            - Region（地区，如中国、北美）

            关系类型包括：
            - HAS_INDICATOR（公司拥有某指标）
            - COMPARED_WITH（指标对比，如同比、环比）
            - LOCATED_IN（公司位于某地区）
            - REVENUE_FROM（公司从某地区获得收入）

            输出格式要求：
            {format_instructions}

            注意：
            1. 数值需包含单位（如亿元、%）
            2. 年份需精确到季度（如有）
            3. 仅抽取文本中明确提到的关系，不做推理
            4. 来源信息请填写传入的source参数

            文本内容：{text}
            来源信息：{source}
            """,
            input_variables=["text", "source"],
            partial_variables={"format_instructions": relation_parser.get_format_instructions()}
        )

        # 执行抽取
        chain = LLMChain(llm=self.llm, prompt=prompt)
        try:
            result = chain.run(text=text, source=source)
            parsed_relations = relation_parser.parse(result).relations
            logger.debug(f"从文本中抽取到{len(parsed_relations)}条实体关系")
            return parsed_relations
        except Exception as e:
            logger.error(f"实体关系抽取失败：{str(e)}，文本：{text[:100]}...")
            return []

    def _clean_entity_name(self, name: str) -> str:
        """清洗实体名称（去除特殊字符、标准化格式）"""
        name = re.sub(r'["\'\\]', '', name).strip()
        # 标准化年份格式
        if re.match(r'\d{4}', name):
            return re.sub(r'年|Q', '', name).upper()
        return name

    def insert_relations(self, relations: List[FinancialRelation]):
        """将实体关系插入知识图谱"""
        for rel in relations:
            try:
                # 清洗实体名称
                e1 = self._clean_entity_name(rel.entity1)
                e2 = self._clean_entity_name(rel.entity2)
                value = rel.value.replace('"', '').replace("'", "")

                # 根据实体类型构建节点和关系
                if rel.entity1_type == "Company" and rel.entity2_type == "Indicator":
                    # 公司-指标关系（如：阿里巴巴 -> 净利润）
                    self.graph.query(f"""
                        MERGE (c:Company {{name: "{e1}"}})
                        MERGE (i:Indicator {{name: "{e2}"}})
                        MERGE (c)-[r:{rel.relation} {{value: "{value}", source: "{rel.source}"}}]->(i)
                    """)
                elif rel.entity1_type == "Indicator" and rel.entity2_type == "Year":
                    # 指标-年份关系（如：净利润 -> 2023）
                    self.graph.query(f"""
                        MERGE (i:Indicator {{name: "{e1}"}})
                        MERGE (y:Year {{value: "{e2}"}})
                        MERGE (i)-[r:{rel.relation} {{value: "{value}", source: "{rel.source}"}}]->(y)
                    """)
                elif rel.entity1_type == "Company" and rel.entity2_type == "Region":
                    # 公司-地区关系（如：腾讯 -> 中国）
                    self.graph.query(f"""
                        MERGE (c:Company {{name: "{e1}"}})
                        MERGE (r:Region {{name: "{e2}"}})
                        MERGE (c)-[rel:{rel.relation} {{source: "{rel.source}"}}]->(r)
                    """)
                elif rel.relation == "COMPARED_WITH":
                    # 指标对比关系（如：2023净利润 -> 2022净利润）
                    self.graph.query(f"""
                        MERGE (i1:Indicator {{name: "{e1}"}})
                        MERGE (i2:Indicator {{name: "{e2}"}})
                        MERGE (i1)-[r:{rel.relation} {{value: "{value}", source: "{rel.source}"}}]->(i2)
                    """)
            except Exception as e:
                logger.error(f"插入关系失败：{str(e)}，关系：{rel}")

    def build_from_chunks(self, chunks: List[Dict[str, Any]]):
        """从文档分块中批量构建知识图谱"""
        if not self.llm:
            raise ValueError("请先通过set_llm方法设置LLM模型")

        logger.info(f"开始从{len(chunks)}个文档分块构建知识图谱...")
        total_relations = 0

        for chunk in tqdm(chunks, desc="构建知识图谱"):
            # 过滤非金融类文档
            if chunk.get("metadata", {}).get("category") != "financial":
                continue

            # 抽取实体关系
            source_info = f"{chunk['metadata'].get('doc_id', 'unknown')}_page{chunk['metadata'].get('page', 0)}"
            relations = self.extract_relations(
                text=chunk.get("content", ""),
                source=source_info
            )

            # 插入图谱
            if relations:
                self.insert_relations(relations)
                total_relations += len(relations)

        logger.info(f"知识图谱构建完成，共插入{total_relations}条实体关系")

    def query_kg(self, query: str) -> str:
        """查询知识图谱获取结构化答案"""
        # 构建图谱查询提示
        prompt = PromptTemplate(
            template="""将用户问题转换为Neo4j Cypher查询语句，仅返回查询语句，不包含其他内容。
            实体类型：Company, Indicator, Year, Region
            关系类型：HAS_INDICATOR, COMPARED_WITH, LOCATED_IN, REVENUE_FROM

            示例：
            用户问题：阿里巴巴2023年的净利润是多少？
            Cypher查询：MATCH (c:Company {name:"阿里巴巴"})-[r:HAS_INDICATOR]->(i:Indicator {name:"净利润"})
                        MATCH (i)-[y:IN_YEAR]->(yr:Year {value:"2023"})
                        RETURN r.value

            用户问题：{query}
            Cypher查询：""",
            input_variables=["query"]
        )

        # 生成Cypher查询
        chain = LLMChain(llm=self.llm, prompt=prompt)
        try:
            cypher = chain.run(query=query).strip()
            logger.debug(f"生成Cypher查询：{cypher}")

            # 执行查询
            result = self.graph.query(cypher)
            return self._format_kg_result(result, query)
        except Exception as e:
            logger.error(f"图谱查询失败：{str(e)}")
            return ""

    def _format_kg_result(self, result: List[Dict], query: str) -> str:
        """格式化图谱查询结果"""
        if not result:
            return "未在知识图谱中找到相关信息"

        # 提取数值信息
        values = []
        for item in result:
            for key, val in item.items():
                values.append(str(val))

        return f"知识图谱查询结果：{'; '.join(values)}"


# ===================== 工具函数 =====================
def load_chunks(chunk_path: str) -> List[Dict[str, Any]]:
    """加载文档分块数据（从all_pdf_page_chunks.json）"""
    with open(chunk_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    logger.info(f"加载了{len(chunks)}个文档分块")
    return chunks


# ===================== 主函数 =====================
def main():
    # 示例用法
    from rag_from_page_chunks import load_quantized_finetuned_llm  # 从RAG模块导入LLM加载函数

    # 1. 加载LLM模型
    tokenizer, model = load_quantized_finetuned_llm(
        model_path="./lora_model",
        quant_bits=4
    )

    # 2. 初始化知识图谱构建器
    kg_builder = FinanceKnowledgeGraphBuilder(
        neo4j_url="bolt://localhost:7687",
        neo4j_username="neo4j",
        neo4j_password="123456"  # 替换为实际密码
    )
    kg_builder.set_llm(model)  # 绑定LLM模型

    # 3. 加载文档分块并构建图谱
    chunks = load_chunks("all_pdf_page_chunks.json")
    kg_builder.build_from_chunks(chunks)

    # 4. 示例查询
    test_query = "广联达2023年的净利润是多少？"
    print(f"查询：{test_query}")
    print(kg_builder.query_kg(test_query))


if __name__ == "__main__":
    main()