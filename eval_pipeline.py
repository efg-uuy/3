import json
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,  # 答案与问题相关性
    context_recall,  # 上下文召回率（溯源完整性）
    context_precision  # 上下文精确率（无冗余）
)
from datasets import Dataset
from typing import Dict, List, Any


def load_test_results(result_path: str) -> Dataset:
    """
    加载测试集结果并转换为RAGAS所需格式
    输入文件格式要求：包含question, retrieved_context, generated_answer, ground_truth_answer, retrieved_source, ground_truth_source字段
    """
    with open(result_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    # 转换为RAGAS评估所需的数据集格式
    formatted_data = []
    for item in results:
        # 确保上下文格式为列表（支持多段上下文）
        contexts = item["retrieved_context"] if isinstance(item["retrieved_context"], list) else [
            item["retrieved_context"]]
        formatted_data.append({
            "question": item["question"],
            "contexts": contexts,
            "answer": item["generated_answer"],
            "ground_truth": item["ground_truth_answer"],
            "retrieved_source": item["retrieved_source"],
            "ground_truth_source": item["ground_truth_source"]
        })

    return Dataset.from_list(formatted_data)


def calculate_source_accuracy(dataset: Dataset) -> Dict[str, float]:
    """
    计算溯源准确率：预测来源（文件名+页码）与真实来源的匹配率
    """
    total = len(dataset)
    if total == 0:
        return {"source_accuracy": 0.0}

    matches = 0
    for item in dataset:
        # 支持多来源匹配（用分号分隔）
        pred_sources = set(str(item["retrieved_source"]).split(";"))
        true_sources = set(str(item["ground_truth_source"]).split(";"))
        # 存在交集即认为匹配成功
        if pred_sources & true_sources:
            matches += 1

    return {"source_accuracy": round(matches / total, 4)}


def calculate_answer_similarity(dataset: Dataset) -> Dict[str, float]:
    """
    计算答案相似度：基于编辑距离的文本相似度（补充RAGAS未覆盖的指标）
    """
    try:
        from rapidfuzz import fuzz
    except ImportError:
        raise ImportError("请安装rapidfuzz库：pip install rapidfuzz")

    similarities = []
    for item in dataset:
        answer = str(item["answer"])
        ground_truth = str(item["ground_truth"])
        # 计算归一化编辑距离相似度
        similarity = fuzz.ratio(answer, ground_truth) / 100.0
        similarities.append(similarity)

    return {"answer_similarity": round(sum(similarities) / len(similarities), 4)}


def evaluate_rag_system(result_path: str, output_path: str = "evaluation/metrics.json") -> Dict[str, Any]:
    """
    评估RAG系统主函数
    :param result_path: 测试结果文件路径（output/test_results.json）
    :param output_path: 评估指标输出路径
    :return: 合并后的评估指标字典
    """
    # 加载并格式化数据
    dataset = load_test_results(result_path)
    print(f"成功加载测试数据，共{len(dataset)}条样本")

    # 计算RAGAS内置指标
    print("开始计算RAGAS指标...")
    ragas_results = evaluate(
        dataset,
        metrics=[
            answer_relevancy,
            context_recall,
            context_precision
        ]
    )
    ragas_metrics = ragas_results.to_dict()["scores"]

    # 计算自定义指标
    print("开始计算自定义指标...")
    source_accuracy = calculate_source_accuracy(dataset)
    answer_similarity = calculate_answer_similarity(dataset)

    # 合并所有指标
    final_metrics = {
        **ragas_metrics, **source_accuracy,
        **answer_similarity
    }

    # 保存评估结果
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, ensure_ascii=False, indent=2)
    print(f"评估完成，结果已保存至{output_path}")
    print("评估指标汇总：")
    for metric, value in final_metrics.items():
        print(f"- {metric}: {value:.4f}")

    return final_metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG系统自动化评估工具")
    parser.add_argument("--result_path", type=str, default="output/test_results.json", help="测试结果文件路径")
    parser.add_argument("--output_path", type=str, default="evaluation/metrics.json", help="评估指标输出路径")
    args = parser.parse_args()

    # 确保evaluation目录存在
    import os

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    evaluate_rag_system(args.result_path, args.output_path)