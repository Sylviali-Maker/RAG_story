"""文档加载模块"""
# 提供小说TXT文件的加载、章节解析和父子块切分功能

from .models import Book, ParentChunk, ChildChunk
from .chapter_parser import parse_chapters
from .text_chunker import chunk_parent
from .document_loader import load_book, load_books_from_dir
