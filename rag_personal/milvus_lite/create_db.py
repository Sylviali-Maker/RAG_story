"""Milvus Lite 本地数据库示例"""
# 创建本地 Milvus 数据库文件 mydb.db，演示集合创建、数据插入和查询

import os
import random
from pymilvus import MilvusClient, DataType


# 数据库文件路径（当前目录下）
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mydb.db")


def main():
    """演示：创建集合、插入测试数据、查询"""
    # 连接本地数据库（自动创建 mydb.db）
    client = MilvusClient(DB_PATH)
    print(f"数据库连接成功: {DB_PATH}")

    # 定义集合 schema
    schema = client.create_schema()
    schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
    schema.add_field("text", DataType.VARCHAR, max_length=512)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=1024)

    # 创建索引参数
    index_params = client.prepare_index_params()
    index_params.add_index("embedding", metric_type="COSINE", index_type="IVF_FLAT", params={"nlist": 128})

    # 创建集合
    COLLECTION_NAME = "test_collection"
    if client.has_collection(COLLECTION_NAME):
        client.drop_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
    )
    print(f"集合 '{COLLECTION_NAME}' 创建成功")

    # 插入测试数据
    test_data = [
        {"text": "郭靖和黃蓉在桃花島上練武", "embedding": [random.random() for _ in range(1024)]},
        {"text": "喬峰在聚賢莊大戰群雄", "embedding": [random.random() for _ in range(1024)]},
        {"text": "韋小寶在皇宮中嬉鬧", "embedding": [random.random() for _ in range(1024)]},
        {"text": "張無忌在光明頂學會乾坤大挪移", "embedding": [random.random() for _ in range(1024)]},
        {"text": "令狐沖在思過崖學會獨孤九劍", "embedding": [random.random() for _ in range(1024)]},
    ]

    insert_result = client.insert(COLLECTION_NAME, test_data)
    print(f"插入 {insert_result['insert_count']} 條數據")

    # 查询测试
    query_vector = [random.random() for _ in range(1024)]
    results = client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vector],
        limit=3,
        output_fields=["text"],
    )

    print("\n查詢結果（Top 3）:")
    for i, hit in enumerate(results[0]):
        print(f"  {i+1}. {hit['entity']['text']} (相似度: {hit['distance']:.4f})")

    print(f"\n數據庫文件已生成: {DB_PATH}")


if __name__ == "__main__":
    main()
