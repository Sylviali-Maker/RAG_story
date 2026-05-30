# -*- coding: utf-8 -*-
"""检查 child_chunks 中的 parent_id 分布"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from pymilvus import MilvusClient
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'rag_personal', 'milvus_lite', 'mydb.db')
COLLECTION = "child_chunks"
client = MilvusClient(DB_PATH)
client.load_collection(COLLECTION)

# 先获取集合总行数，动态设置 limit
stats = client.get_collection_stats(COLLECTION)
total_rows = stats["row_count"]

# 查询所有 parent_id 和 chapter_title
results = client.query(
    collection_name=COLLECTION,
    filter='',
    output_fields=["parent_id", "chapter_title"],
    limit=total_rows,
)

# 统计去重
parent_map = {}
for r in results:
    pid = r["parent_id"]
    if pid not in parent_map:
        parent_map[pid] = r["chapter_title"]

print(f"总子块数: {len(results)}")
print(f"去重后 parent_id 数量: {len(parent_map)}")
print("\n前10个 parent_id:")
for i, (pid, title) in enumerate(list(parent_map.items())[:10]):
    print(f"  {i+1}. {pid} -> {title}")

client.release_collection(COLLECTION)
