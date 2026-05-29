"""数据模型定义"""
# 定义文档加载模块的核心数据结构

from dataclasses import dataclass, field
from typing import List
import uuid


@dataclass
class Book:
    """小说：最高层级分组"""
    # 唯一标识
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # 书名
    name: str = ""
    # 原始文件路径
    file_path: str = ""


@dataclass
class ParentChunk:
    """父块：章节标题 + 完整正文"""
    # 唯一标识
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # 关联的小说ID
    book_id: str = ""
    # 章节编号
    chapter_number: int = 0
    # 章节标题
    title: str = ""
    # 章节完整正文
    content: str = ""


@dataclass
class ChildChunk:
    """子块：对父块正文的语义切片"""
    # 唯一标识
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # 关联的小说ID
    book_id: str = ""
    # 关联的父块ID
    parent_id: str = ""
    # 章节标题（同步挂载）
    chapter_title: str = ""
    # 语义切片文本
    text: str = ""
    # 块序号
    chunk_index: int = 0
