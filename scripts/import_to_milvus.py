"""导入射雕英雄传到 Milvus"""
# 只处理射雕英雄传，分批向量化后写入 Milvus Lite

import sys
import os
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from pymilvus import MilvusClient
from rag_personal.loader import load_book
from rag_personal.embedder import Embedder
from rag_personal.milvus_lite.store import create_collection, create_index, insert_chunks
from rag_personal.logger import get_logger

# 配置
FILE_PATH = r"C:\Users\sylvia\Downloads\jinyong\射雕英雄传@wuxiashuku_com.txt"
DB_PATH = os.path.join(PROJECT_ROOT, "rag_personal", "milvus_lite", "mydb.db")
COLLECTION = "child_chunks"
BATCH_SIZE = 64


def main():
    logger = get_logger("import")
    step_times = []

    # 加载模型
    logger.info("[1/4] 加载 bge-m3 模型...")
    start = time.time()
    embedder = Embedder()
    elapsed = time.time() - start
    step_times.append(("加载模型", elapsed))
    logger.info(f"  耗时 {elapsed:.1f}秒")

    # 加载小说
    logger.info("[2/4] 加载射雕英雄传...")
    start = time.time()
    book, parents, children = load_book(FILE_PATH)
    elapsed = time.time() - start
    step_times.append(("加载小说", elapsed))
    logger.info(f"  {book.name}: {len(parents)}章, {len(children)}子块, 耗时 {elapsed:.1f}秒")

    # 向量化
    logger.info(f"[3/4] 向量化 {len(children)} 子块 (batch_size={BATCH_SIZE})...")
    start = time.time()
    embeddings = embedder.encode_chunks(children, batch_size=BATCH_SIZE)
    elapsed = time.time() - start
    step_times.append(("向量化", elapsed))
    logger.info(f"  向量形状: {embeddings.shape}, 耗时 {elapsed:.1f}秒")

    # 写入 Milvus
    logger.info("[4/4] 写入 Milvus Lite...")
    start = time.time()
    client = MilvusClient(DB_PATH)
    create_collection(client, COLLECTION)
    total = insert_chunks(client, COLLECTION, children, embeddings, batch_size=500)
    logger.info(f"  插入 {total} 条")

    # 数据导入完毕后建索引
    logger.info("  创建向量索引...")
    create_index(client, COLLECTION)
    elapsed = time.time() - start
    step_times.append(("写入+建索引", elapsed))
    logger.info(f"  耗时 {elapsed:.1f}秒")

    # 汇总
    total_time = sum(t for _, t in step_times)
    logger.info("")
    logger.info("=" * 50)
    logger.info("导入完成汇总")
    logger.info("=" * 50)
    for name, elapsed in step_times:
        logger.info(f"  {name:12s}  {elapsed:8.1f}秒")
    logger.info("-" * 50)
    logger.info(f"  {'总计':12s}  {total_time:8.1f}秒")
    logger.info(f"  数据库: {DB_PATH}")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
