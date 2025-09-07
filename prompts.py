#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
图片分析相关的提示词模板（针对财务图表优化）
"""


def get_image_analysis_prompt(
        title_max_length: int,
        description_max_length: int,
        is_financial: bool = True  # 新增：是否为金融图表分析
) -> str:
    """
    生成图片分析的提示词，特别优化了财务图表的专业分析维度。

    Args:
        title_max_length: 标题最大长度。
        description_max_length: 描述最大长度。
        is_financial: 是否针对金融财报图表进行专项分析

    Returns:
        格式化的提示词字符串。
    """
    # 基础分析维度（适用于所有图片类型）
    base_analysis = """
1. 图像类型（图表、示意图、照片等，若为图表需说明具体类型：折线图/柱状图/饼图/表格等）
2. 主要内容/主题（核心展示的信息）
3. 包含的关键信息点（数值、标签、标题等可识别元素）
4. 图像的可能用途
"""

    # 金融图表专项分析维度（参考Mattral项目的财务图表解析逻辑）
    financial_analysis = """
5. 财务指标识别（如营业收入、净利润、毛利率等核心指标）
6. 数据维度分析（时间维度：年度/季度/月度；业务维度：产品/区域/部门等）
7. 关键数据点提取（最大值/最小值/峰值/谷值及对应时间点）
8. 趋势分析（增长/下降/波动及幅度描述，尽可能量化）
9. 单位与范围（数据单位：亿元/万元/%；数值范围区间）
"""

    # 组合分析维度
    analysis_content = base_analysis + (financial_analysis if is_financial else "")

    return f"""请分析这张图片并生成一个{title_max_length}字以内的标题、{description_max_length}字以内的详细描述，使用JSON格式输出。

分析以下方面:{analysis_content}

输出格式必须严格为:
{{
  "title": "标题({title_max_length}字以内，需包含核心财务指标如适用)",
  "description": "详细描述({description_max_length}字以内，需包含关键数据和趋势分析如适用)",
  "type": "图像类型",
  "core_metrics": ["核心财务指标列表，如无则为空数组"],
  "key_data_points": ["关键数据点列表，如无则为空数组"]
}}

注意事项:
- 若为财务图表，标题需包含核心指标（如"2023年季度净利润趋势图"）
- 描述需优先体现量化数据和趋势（如"Q3净利润1.8亿元，环比增长12%"）
- 核心财务指标需使用规范术语（如"净利润"而非"净利"，"同比增长率"而非"同比增长"）
- 确保所有提取的数据可追溯至图像内容，不编造信息

只返回JSON，不要有其他说明文字。
"""
