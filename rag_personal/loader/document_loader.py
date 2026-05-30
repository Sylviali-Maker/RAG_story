"""文档加载器"""
# 读取TXT文件，去除文件头，解析章节，生成父子块

import os
import re
from typing import List, Tuple
from .models import Book, ParentChunk, ChildChunk
from .chapter_parser import parse_chapters
from .text_chunker import chunk_parent


# 文件头与正文的分隔符
_BODY_SEPARATOR = "----------小说正文开始----------"

# 文件名中需去除的后缀
_NAME_SUFFIX_PATTERN = re.compile(r"@.*$")


def extract_book_name(file_path: str) -> str:
    """从文件路径提取书名，去掉 @wuxiashuku_com 等后缀"""
    filename = os.path.splitext(os.path.basename(file_path))[0]
    return _NAME_SUFFIX_PATTERN.sub("", filename)


def load_txt(file_path: str) -> str:
    """读取TXT文件（自动处理UTF-8 BOM）

    参数:
        file_path: 文件路径

    异常:
        FileNotFoundError: 文件不存在
        UnicodeDecodeError: 文件编码非 UTF-8
    """
    try:
        with open(file_path, "r", encoding="utf-8-sig") as f:
            return f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"文件不存在: {file_path}")
    except UnicodeDecodeError:
        raise UnicodeDecodeError(f"文件编码错误（需 UTF-8）: {file_path}")


def extract_body(full_text: str) -> str:
    """去除文件头，仅保留正文"""
    if _BODY_SEPARATOR in full_text:
        return full_text.split(_BODY_SEPARATOR, 1)[1]
    return full_text


def load_book(file_path: str) -> Tuple[Book, List[ParentChunk], List[ChildChunk]]:
    """加载单本小说

    参数:
        file_path: TXT文件路径

    返回:
        (Book, 父块列表, 子块列表)
    """
    # 创建书籍对象
    book = Book(
        name=extract_book_name(file_path),
        file_path=file_path,
    )

    # 读取文件并去除文件头
    full_text = load_txt(file_path)
    body_text = extract_body(full_text)

    # 解析章节（父块）
    parents = parse_chapters(body_text, book.id)

    # 为每个父块生成子块
    all_children = []
    for parent in parents:
        children = chunk_parent(parent)
        all_children.extend(children)

    return book, parents, all_children


def load_books_from_dir(dir_path: str) -> Tuple[List[Book], List[ParentChunk], List[ChildChunk]]:
    """加载目录下所有TXT小说

    参数:
        dir_path: 目录路径

    返回:
        (书籍列表, 所有父块列表, 所有子块列表)
    """
    all_books = []
    all_parents = []
    all_children = []

    for filename in os.listdir(dir_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(dir_path, filename)
            book, parents, children = load_book(file_path)
            all_books.append(book)
            all_parents.extend(parents)
            all_children.extend(children)

    return all_books, all_parents, all_children
