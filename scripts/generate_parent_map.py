# -*- coding: utf-8 -*-
"""生成 parent_map.json：parent_id → {title, content} 映射文件"""
# 从 Milvus 获取 parent_id，从原始 TXT 获取父块内容，通过 chapter_title 匹配生成映射

import sys
import os
import json
import io
import argparse

# 设置 UTF-8 输出
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 路径配置
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from pymilvus import MilvusClient
from rag_personal.loader import load_book

# 默认配置
_DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "rag_personal", "milvus_lite", "mydb.db")
_DEFAULT_COLLECTION = "child_chunks"
_DEFAULT_OUTPUT = os.path.join(PROJECT_ROOT, "parent_map.json")


def get_parent_ids_from_milvus(db_path, collection):
    """从 Milvus 查询所有 parent_id 和 chapter_title 的映射"""
    client = MilvusClient(db_path)
    client.load_collection(collection)

    # 先获取总行数
    stats = client.get_collection_stats(collection)
    total_rows = stats["row_count"]

    # 查询所有子块的 parent_id 和 chapter_title
    results = client.query(
        collection_name=collection,
        filter='',
        output_fields=["parent_id", "chapter_title"],
        limit=total_rows,
    )
    client.release_collection(collection)

    # 去重：parent_id → chapter_title
    parent_map = {}
    for r in results:
        pid = r["parent_id"]
        if pid not in parent_map:
            parent_map[pid] = r["chapter_title"]

    return parent_map


def get_parent_chunks_from_file(file_path):
    """从原始 TXT 文件加载父块（含 title 和 content）"""
    book, parents, children = load_book(file_path)
    # 返回 {title: content} 映射
    return {p.title: p.content for p in parents}


def main():
    # 命令行参数
    parser = argparse.ArgumentParser(description="生成 parent_map.json 映射文件")
    parser.add_argument("file", help="小说 TXT 文件路径")
    parser.add_argument("--db", default=_DEFAULT_DB_PATH, help="数据库路径")
    parser.add_argument("--collection", default=_DEFAULT_COLLECTION, help="集合名称")
    parser.add_argument("--output", default=_DEFAULT_OUTPUT, help="输出 JSON 文件路径")
    args = parser.parse_args()

    print("[1/3] 从 Milvus 查询 parent_id...")
    id_to_title = get_parent_ids_from_milvus(args.db, args.collection)
    print(f"  去重后 {len(id_to_title)} 个 parent_id")

    print("[2/3] 从原始文件加载父块内容...")
    title_to_content = get_parent_chunks_from_file(args.file)
    print(f"  加载 {len(title_to_content)} 个章节")

    print("[3/3] 匹配并生成 parent_map.json...")
    parent_map = {}
    unmatched = []
    for pid, title in id_to_title.items():
        if title in title_to_content:
            parent_map[pid] = {
                "title": title,
                "content": title_to_content[title],
            }
        else:
            unmatched.append(title)

    # 写入 JSON 文件
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(parent_map, f, ensure_ascii=False, indent=2)

    print(f"  写入 {len(parent_map)} 条到 {args.output}")
    if unmatched:
        print(f"  未匹配: {unmatched}")

    # 汇总
    print()
    print("=" * 50)
    print(f"parent_map.json 生成完成")
    print(f"  总条目: {len(parent_map)}")
    print(f"  文件路径: {args.output}")
    print("=" * 50)


if __name__ == "__main__":
    main()
