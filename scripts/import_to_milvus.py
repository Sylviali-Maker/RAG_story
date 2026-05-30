"""导入射雕英雄传到 Milvus"""
# 只处理射雕英雄传，分批向量化后写入 Milvus Lite

import sys
import os
import time
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from pymilvus import MilvusClient
from rag_personal.loader import load_book
from rag_personal.embedder import Embedder
from rag_personal.milvus_lite.store import create_collection, create_index, insert_chunks
from rag_personal.logger import get_logger

# 默认配置
_DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "rag_personal", "milvus_lite", "mydb.db")
_DEFAULT_COLLECTION = "child_chunks"
_DEFAULT_BATCH_SIZE = 64


def main():
    # 命令行参数
    parser = argparse.ArgumentParser(description="导入小说 TXT 到 Milvus")
    parser.add_argument("file", help="小说 TXT 文件路径")
    parser.add_argument("--db", default=_DEFAULT_DB_PATH, help="数据库路径")
    parser.add_argument("--collection", default=_DEFAULT_COLLECTION, help="集合名称")
    parser.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE, help="向量化批大小")
    args = parser.parse_args()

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
    logger.info("[2/4] 加载小说...")
    start = time.time()
    book, parents, children = load_book(args.file)
    elapsed = time.time() - start
    step_times.append(("加载小说", elapsed))
    logger.info(f"  {book.name}: {len(parents)}章, {len(children)}子块, 耗时 {elapsed:.1f}秒")

    # 向量化
    logger.info(f"[3/4] 向量化 {len(children)} 子块 (batch_size={args.batch_size})...")
    start = time.time()
    embeddings = embedder.encode_chunks(children, batch_size=args.batch_size)
    elapsed = time.time() - start
    step_times.append(("向量化", elapsed))
    logger.info(f"  向量形状: {embeddings.shape}, 耗时 {elapsed:.1f}秒")

    # 写入 Milvus
    logger.info("[4/4] 写入 Milvus Lite...")
    start = time.time()
    client = MilvusClient(args.db)
    create_collection(client, args.collection, drop_if_exists=True)
    total = insert_chunks(client, args.collection, children, embeddings, batch_size=500)
    logger.info(f"  插入 {total} 条")

    # 数据导入完毕后建索引
    logger.info("  创建向量索引...")
    create_index(client, args.collection)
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
    logger.info(f"  数据库: {args.db}")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
