"""文本分块器"""
# 对父块正文进行语义分块，生成子块

import re
from typing import List
from .models import ParentChunk, ChildChunk


# 分块参数
_MAX_CHUNK_SIZE = 600   # 单个子块最大字符数
_OVERLAP_SIZE = 100     # 块间重叠字符数

# 句子边界正则
_SENTENCE_PATTERN = re.compile(r'[^。！？…]*[。！？…]+')


def _split_by_paragraphs(text: str) -> List[str]:
    """按段落切分文本"""
    paragraphs = re.split(r'\n+', text)
    return [p.strip() for p in paragraphs if p.strip()]


def _split_long_paragraph(paragraph: str) -> List[str]:
    """对过长段落按句子边界切分"""
    if len(paragraph) <= _MAX_CHUNK_SIZE:
        return [paragraph]

    sentences = _SENTENCE_PATTERN.findall(paragraph)
    if not sentences:
        # 无法按句子切分，按固定长度硬切
        return [paragraph[i:i + _MAX_CHUNK_SIZE] for i in range(0, len(paragraph), _MAX_CHUNK_SIZE)]

    chunks = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) > _MAX_CHUNK_SIZE and current:
            chunks.append(current)
            current = sentence
        else:
            current += sentence

    # 检查是否有无标点尾句被遗漏
    matched_len = sum(len(s) for s in sentences)
    if matched_len < len(paragraph):
        tail = paragraph[matched_len:]
        if len(current) + len(tail) > _MAX_CHUNK_SIZE and current:
            chunks.append(current)
            chunks.append(tail)
        else:
            current += tail

    if current:
        chunks.append(current)
    return chunks


def _merge_small(chunks: List[str]) -> List[str]:
    """合并过小的连续块"""
    if not chunks:
        return chunks

    merged = []
    buffer = ""
    for chunk in chunks:
        if len(buffer) + len(chunk) <= _MAX_CHUNK_SIZE:
            buffer += chunk
        else:
            if buffer:
                merged.append(buffer)
            buffer = chunk
    if buffer:
        merged.append(buffer)
    return merged


def _add_overlap(chunks: List[str]) -> List[str]:
    """为块之间添加重叠内容"""
    if len(chunks) <= 1:
        return chunks

    result = [chunks[0]]
    for i in range(1, len(chunks)):
        prev = chunks[i - 1]
        overlap = prev[-_OVERLAP_SIZE:] if len(prev) > _OVERLAP_SIZE else prev
        result.append(overlap + chunks[i])
    return result


def chunk_parent(parent: ParentChunk) -> List[ChildChunk]:
    """将父块正文切分为子块列表

    参数:
        parent: 父块对象

    返回:
        子块列表，每个子块挂载 book_id、parent_id 和章节标题
    """
    content = parent.content
    if not content:
        return []

    # 按段落切分
    paragraphs = _split_by_paragraphs(content)

    # 过长段落按句子切分
    chunks = []
    for para in paragraphs:
        if len(para) > _MAX_CHUNK_SIZE:
            chunks.extend(_split_long_paragraph(para))
        else:
            chunks.append(para)

    # 合并过小的块
    chunks = _merge_small(chunks)

    # 添加块间重叠
    chunks = _add_overlap(chunks)

    # 生成子块对象
    child_chunks = []
    for idx, text in enumerate(chunks):
        child_chunks.append(ChildChunk(
            book_id=parent.book_id,
            parent_id=parent.id,
            chapter_title=parent.title,
            text=text,
            chunk_index=idx,
        ))

    return child_chunks
