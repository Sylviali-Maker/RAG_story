"""Milvus Lite 向量存储模块"""
# 提供集合创建、数据插入和向量检索功能

from .store import create_collection, create_index, insert_chunks, search
