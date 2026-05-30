"""Milvus 向量存储模块"""
# 封装 Milvus 集合的创建、插入和检索操作

from typing import List, Optional
import numpy as np
from pymilvus import MilvusClient, DataType
from rag_personal.logger import get_logger

logger = get_logger("store")


# 默认集合名称
DEFAULT_COLLECTION = "child_chunks"

# 向量维度（bge-m3）
VECTOR_DIM = 1024


def create_collection(
    client: MilvusClient,
    collection_name: str = DEFAULT_COLLECTION,
    dim: int = VECTOR_DIM,
    drop_if_exists: bool = False,
) -> None:
    """创建集合，不创建索引

    参数:
        client: Milvus 客户端
        collection_name: 集合名称
        dim: 向量维度
        drop_if_exists: 集合已存在时是否删除重建（默认 False，不删除）
    """
    # 如已存在，根据参数决定是否删除
    if client.has_collection(collection_name):
        if drop_if_exists:
            logger.warning(f"集合 '{collection_name}' 已存在，正在删除重建...")
            client.drop_collection(collection_name)
        else:
            logger.info(f"集合 '{collection_name}' 已存在，跳过创建")
            return

    # 定义 schema
    schema = client.create_schema()
    schema.add_field("id", DataType.VARCHAR, max_length=64, is_primary=True)
    schema.add_field("book_id", DataType.VARCHAR, max_length=64)
    schema.add_field("parent_id", DataType.VARCHAR, max_length=64)
    schema.add_field("chapter_title", DataType.VARCHAR, max_length=256)
    schema.add_field("text", DataType.VARCHAR, max_length=2048)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dim)

    # 创建集合（不带索引）
    client.create_collection(
        collection_name=collection_name,
        schema=schema,
    )


def create_index(
    client: MilvusClient,
    collection_name: str = DEFAULT_COLLECTION,
) -> None:
    """为向量字段创建索引（数据导入完毕后调用）

    参数:
        client: Milvus 客户端
        collection_name: 集合名称
    """
    # 定义索引参数
    index_params = client.prepare_index_params()
    index_params.add_index(
        "embedding",
        metric_type="COSINE",
        index_type="IVF_FLAT",
        params={"nlist": 128},
    )

    # 创建索引
    client.create_index(
        collection_name=collection_name,
        index_params=index_params,
    )


def insert_chunks(
    client: MilvusClient,
    collection_name: str,
    child_chunks: list,
    embeddings: np.ndarray,
    batch_size: int = 500,
) -> int:
    """将子块和向量批量插入 Milvus

    参数:
        client: Milvus 客户端
        collection_name: 集合名称
        child_chunks: ChildChunk 对象列表
        embeddings: 向量数组，形状 (子块数量, 向量维度)
        batch_size: 每批插入数量

    返回:
        插入的总记录数

    异常:
        ValueError: 子块数量与向量数量不匹配
    """
    if len(child_chunks) != len(embeddings):
        raise ValueError(
            f"子块数量({len(child_chunks)})与向量数量({len(embeddings)})不匹配"
        )

    total = 0
    for i in range(0, len(child_chunks), batch_size):
        batch_chunks = child_chunks[i:i + batch_size]
        batch_embeddings = embeddings[i:i + batch_size]

        # 组装数据
        data = []
        for chunk, emb in zip(batch_chunks, batch_embeddings):
            truncated_text = chunk.text[:2048]
            if len(chunk.text) > 2048:
                logger.warning(f"  子块 {chunk.id} 文本已截断: {len(chunk.text)} -> 2048 字符")
            data.append({
                "id": chunk.id,
                "book_id": chunk.book_id,
                "parent_id": chunk.parent_id,
                "chapter_title": chunk.chapter_title,
                "text": truncated_text,
                "chunk_index": chunk.chunk_index,
                "embedding": emb.tolist(),
            })

        try:
            result = client.insert(collection_name, data)
            total += result["insert_count"]
        except Exception as e:
            logger.error(f"  插入批次 {i // batch_size + 1} 失败: {e}")
            raise

        done = min(i + batch_size, len(child_chunks))
        logger.info(f"  入库进度: {done}/{len(child_chunks)} ({done * 100 // len(child_chunks)}%)")

    return total


def search(
    client: MilvusClient,
    collection_name: str,
    query_vector: list,
    top_k: int = 5,
) -> list:
    """向量检索

    参数:
        client: Milvus 客户端
        collection_name: 集合名称
        query_vector: 查询向量（list[float]）
        top_k: 返回结果数量

    返回:
        检索结果列表，每项包含 text、chapter_title、book_id、score

    异常:
        RuntimeError: 集合未加载或查询失败
    """
    try:
        results = client.search(
            collection_name=collection_name,
            data=[query_vector],
            limit=top_k,
            output_fields=["text", "chapter_title", "book_id", "parent_id", "chunk_index"],
        )
    except Exception as e:
        raise RuntimeError(f"向量检索失败（集合: {collection_name}）: {e}")

    hits = []
    for hit in results[0]:
        hits.append({
            "text": hit["entity"]["text"],
            "chapter_title": hit["entity"]["chapter_title"],
            "book_id": hit["entity"]["book_id"],
            "parent_id": hit["entity"]["parent_id"],
            "chunk_index": hit["entity"]["chunk_index"],
            "score": hit["distance"],
        })

    return hits
