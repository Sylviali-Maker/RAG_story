# -*- coding: utf-8 -*-
"""详细检查数据库状态"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from pymilvus import MilvusClient
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'rag_personal', 'milvus_lite', 'mydb.db')
client = MilvusClient(DB_PATH)

# 检查 child_chunks 集合
COLLECTION = "child_chunks"
client.load_collection(COLLECTION)

# 1. 查看 schema 完整字段
info = client.describe_collection(COLLECTION)
print("=== child_chunks schema ===")
for f in info['fields']:
    print(f"  {f['name']}: {f['type']}")

# 2. 查看数据条数
stats = client.get_collection_stats(COLLECTION)
print(f"\n=== 数据条数: {stats['row_count']} ===")

# 3. 查询前2条完整数据（不含embedding）
results = client.query(
    collection_name=COLLECTION,
    filter='',
    output_fields=['id', 'book_id', 'parent_id', 'chapter_title', 'text', 'chunk_index'],
    limit=2,
)
print("\n=== 前2条数据 ===")
for i, r in enumerate(results):
    r_copy = dict(r)
    if 'text' in r_copy and len(str(r_copy['text'])) > 80:
        r_copy['text'] = str(r_copy['text'])[:80] + '...'
    print(f"  {i+1}. {r_copy}")

# 4. 检查索引是否存在
print("\n=== 索引信息 ===")
try:
    indexes = client.describe_index(COLLECTION, "embedding")
    print(f"  embedding 索引: {indexes}")
except Exception as e:
    print(f"  无索引: {e}")

client.release_collection(COLLECTION)
