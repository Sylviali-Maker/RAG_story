# -*- coding: utf-8 -*-
"""查看数据库内容"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from pymilvus import MilvusClient
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'rag_personal', 'milvus_lite', 'mydb.db')
client = MilvusClient(DB_PATH)

# 列出所有集合
collections = client.list_collections()
print(f'数据库中的集合: {collections}')
print('=' * 60)

for col_name in collections:
    # 先加载集合
    client.load_collection(col_name)

    # 获取集合信息
    info = client.describe_collection(col_name)
    stats = client.get_collection_stats(col_name)
    row_count = stats['row_count']

    print(f'集合: {col_name}')
    print(f'  行数: {row_count}')
    fields = [f['name'] for f in info['fields']]
    print(f'  字段: {fields}')

    if row_count > 0:
        # 查询前3条数据
        results = client.query(
            collection_name=col_name,
            filter='',
            output_fields=['*'],
            limit=3,
        )
        print(f'  前3条数据:')
        for i, r in enumerate(results):
            # 不打印 embedding（太长）
            display = {k: v for k, v in r.items() if k != 'embedding'}
            # 截断 text 字段
            if 'text' in display and len(str(display['text'])) > 100:
                display['text'] = str(display['text'])[:100] + '...'
            print(f'    {i+1}. {display}')

    # 释放集合
    client.release_collection(col_name)
    print()
