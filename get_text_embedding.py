from http import client
from openai import OpenAI, RateLimitError
from dotenv import load_dotenv
import os
import torch
import clip
from PIL import Image
import numpy as np
from typing import List, Dict, Optional, Tuple, Union
from tqdm import tqdm
import json

# 加载环境变量
load_dotenv()

# 初始化CLIP模型用于图像-文本相似度计算
device = "cuda" if torch.cuda.is_available() else "cpu"
try:
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
except Exception as e:
    print(f"CLIP模型加载失败: {e}")
    clip_model = None
    clip_preprocess = None


def load_embedding_model(model_config: Dict) -> Any:
    """
    支持加载通用API模型或本地微调模型
    :param model_config: 模型配置字典
    :return: 加载的模型实例
    """
    model_type = model_config.get("type")

    if model_type == "local":
        # 加载本地微调模型（如BGE-M3-Finance）
        try:
            from sentence_transformers import SentenceTransformer
            model_path = model_config.get("path")
            if not model_path:
                raise ValueError("本地模型配置缺少path参数")

            model = SentenceTransformer(model_path)
            print(f"✅ 成功加载本地微调模型: {model_path}")
            return model
        except ImportError:
            raise ImportError("加载本地模型需要安装sentence-transformers: pip install sentence-transformers")
        except Exception as e:
            raise RuntimeError(f"本地模型加载失败: {str(e)}")

    elif model_type == "api":
        # 加载API模型（如OpenAI Embedding）
        api_key = model_config.get("api_key")
        base_url = model_config.get("base_url")

        if not api_key or not base_url:
            raise ValueError("API模型配置缺少api_key或base_url参数")

        client = OpenAI(api_key=api_key, base_url=base_url)
        print(f"✅ 成功初始化API模型客户端: {base_url}")
        return client

    else:
        raise ValueError(f"不支持的模型类型: {model_type}，可选类型为'local'或'api'")


def get_text_embedding(
        texts: List[str],
        model_config: Dict,
        batch_size: int = 64
) -> List[List[float]]:
    """
    获取文本的嵌入向量，支持本地微调模型和API模型
    :param texts: 文本列表
    :param model_config: 模型配置字典
    :param batch_size: 批处理大小（仅对本地模型有效）
    :return: 嵌入向量列表
    """
    if not texts:
        return []

    # 加载模型
    model = load_embedding_model(model_config)
    model_type = model_config.get("type")

    # 本地微调模型处理逻辑
    if model_type == "local":
        all_embeddings = []
        total = len(texts)
        iterator = range(0, total, batch_size)

        if total > 1:
            iterator = tqdm(iterator, desc="本地模型生成嵌入", unit="batch")

        for i in iterator:
            batch_texts = texts[i:i + batch_size]
            # 对金融领域文本进行特殊处理，提升嵌入质量
            if "finance" in model_config.get("model", "").lower():
                batch_texts = [f"金融领域文本: {text}" for text in batch_texts]

            embeddings = model.encode(batch_texts, convert_to_tensor=False)
            all_embeddings.extend(embeddings.tolist())

        return all_embeddings

    # API模型处理逻辑
    elif model_type == "api":
        model_name = model_config.get("model")
        if not model_name:
            raise ValueError("API模型配置缺少model参数")

        all_embeddings = []
        total = len(texts)
        iterator = range(0, total, batch_size)

        if total > 1:
            iterator = tqdm(iterator, desc="API生成嵌入", unit="batch")

        for i in iterator:
            batch_texts = texts[i:i + batch_size]
            retry_count = 0

            while True:
                try:
                    response = model.embeddings.create(
                        model=model_name,
                        input=batch_texts
                    )
                    batch_embeddings = [embedding.embedding for embedding in response.data]
                    all_embeddings.extend(batch_embeddings)
                    break
                except RateLimitError as e:
                    retry_count += 1
                    if retry_count > 5:
                        raise RuntimeError(f"达到最大重试次数，API调用失败: {str(e)}")
                    print(f"RateLimitError: 等待10秒后重试（第{retry_count}次）...")
                    import time
                    time.sleep(10)
                except Exception as e:
                    raise RuntimeError(f"API调用失败: {str(e)}")

        return all_embeddings

    else:
        raise ValueError(f"不支持的模型类型: {model_type}")


def get_image_embedding(image_path: str) -> Optional[np.ndarray]:
    """
    使用CLIP模型获取图像的嵌入向量
    :param image_path: 图像文件路径
    :return: 图像嵌入向量，若失败则返回None
    """
    if not clip_model or not clip_preprocess:
        print("CLIP模型未初始化，无法获取图像嵌入")
        return None

    try:
        image = Image.open(image_path).convert("RGB")
        image_input = clip_preprocess(image).unsqueeze(0).to(device)

        with torch.no_grad():
            image_embedding = clip_model.encode_image(image_input)

        # 归一化并转换为numpy数组
        return image_embedding.cpu().numpy().flatten()
    except Exception as e:
        print(f"获取图像嵌入失败: {e}")
        return None


def calculate_text_similarity(image_embedding: np.ndarray, text_embeddings: List[np.ndarray]) -> List[float]:
    """
    计算图像嵌入与文本嵌入之间的余弦相似度
    :param image_embedding: 图像嵌入向量
    :param text_embeddings: 文本嵌入向量列表
    :return: 相似度列表
    """
    # 归一化向量
    image_embedding = image_embedding / np.linalg.norm(image_embedding)
    similarities = []

    for text_emb in text_embeddings:
        text_emb = text_emb / np.linalg.norm(text_emb)
        similarity = np.dot(image_embedding, text_emb)
        similarities.append(float(similarity))

    return similarities


def get_top_text_ids(image_embedding: np.ndarray, text_embeddings: List[np.ndarray], text_ids: List[str],
                     top_k: int = 3) -> List[str]:
    """
    获取与图像最相似的前k个文本ID
    :param image_embedding: 图像嵌入向量
    :param text_embeddings: 文本嵌入向量列表
    :param text_ids: 文本ID列表
    :param top_k: 取前k个结果
    :return: 最相似的文本ID列表
    """
    if len(text_embeddings) != len(text_ids):
        raise ValueError("文本嵌入与文本ID数量不匹配")

    similarities = calculate_text_similarity(image_embedding, text_embeddings)

    # 按相似度排序并获取前k个文本ID
    sorted_indices = np.argsort(similarities)[::-1]
    top_indices = sorted_indices[:top_k]

    return [text_ids[i] for i in top_indices]


def process_image_chunk(
        image_path: str,
        text_chunks: List[Dict[str, str]],  # 格式: [{"id": "text_id1", "content": "text_content1"}, ...]
        model_config: Dict
) -> Dict[str, Union[Optional[np.ndarray], List[str]]]:
    """
    处理图像Chunk，获取图像嵌入并找到最相似的前3个文本Chunk ID
    :param image_path: 图像路径
    :param text_chunks: 文本Chunk列表
    :param model_config: 嵌入模型配置
    :return: 包含图像嵌入和关联文本ID的字典
    """
    # 获取图像嵌入
    image_embedding = get_image_embedding(image_path)

    if image_embedding is None or not image_embedding.any():
        return {"image_embedding": None, "related_text_ids": []}

    # 获取文本嵌入
    text_contents = [chunk["content"] for chunk in text_chunks]
    text_ids = [chunk["id"] for chunk in text_chunks]
    text_embeddings = get_text_embedding(
        text_contents,
        model_config=model_config
    )

    # 转换为numpy数组以便计算相似度
    text_embeddings_np = [np.array(emb) for emb in text_embeddings]

    # 获取最相似的前3个文本ID
    top_text_ids = get_top_text_ids(image_embedding, text_embeddings_np, text_ids, top_k=3)

    return {
        "image_embedding": image_embedding.tolist(),
        "related_text_ids": top_text_ids
    }


# 示例配置与使用
if __name__ == "__main__":
    # 1. 本地微调金融模型配置（例如：BGE-M3-Finance）
    finetuned_config = {
        "type": "local",
        "path": "./finetuned_bge_m3",  # 微调模型保存路径
        "model": "bge-m3-finance"  # 模型名称（用于标识）
    }

    # 2. API模型配置（例如：OpenAI Embedding）
    api_config = {
        "type": "api",
        "api_key": os.getenv("OPENAI_API_KEY"),
        "base_url": os.getenv("OPENAI_BASE_URL"),
        "model": "text-embedding-ada-002"
    }

    # 测试文本（金融领域术语）
    test_texts = [
        "净利润同比增长率为15.7%",
        "资产减值损失增加2000万元",
        "毛利率较上季度提升2.3个百分点",
        "营业收入环比下降5.2%"
    ]

    # 测试本地微调模型
    try:
        print("\n=== 测试本地微调模型 ===")
        embeddings = get_text_embedding(test_texts, finetuned_config)
        print(f"生成嵌入数量: {len(embeddings)}")
        print(f"嵌入维度: {len(embeddings[0])}")
    except Exception as e:
        print(f"本地模型测试失败: {e}")

    # 测试API模型（如果有配置）
    if os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_BASE_URL"):
        try:
            print("\n=== 测试API模型 ===")
            embeddings = get_text_embedding(test_texts, api_config)
            print(f"生成嵌入数量: {len(embeddings)}")
            print(f"嵌入维度: {len(embeddings[0])}")
        except Exception as e:
            print(f"API模型测试失败: {e}")
