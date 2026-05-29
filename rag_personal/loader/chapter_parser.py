"""章节解析器"""
# 解析小说正文中的章回标题，按章节切分文本

import re
from typing import List
from .models import ParentChunk


# 中文数字到阿拉伯数字的映射
_CN_DIGITS = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    "百": 100, "千": 1000,
}

# 章回标题正则：匹配行首的 "第N回" 或 "第N回 标题"
# 支持中文数字和阿拉伯数字，排除括号内的章末标记如 "(第三回完)"
_CHAPTER_PATTERN = re.compile(
    r"^第([0-9一二三四五六七八九十百千]+)回\s*(.*)$",
    re.MULTILINE,
)


def cn_to_arabic(cn_str: str) -> int:
    """中文数字字符串转阿拉伯数字"""
    # 阿拉伯数字直接返回
    if cn_str.isdigit():
        return int(cn_str)

    result = 0
    current = 0
    for char in cn_str:
        value = _CN_DIGITS.get(char, 0)
        if value >= 10:
            if current == 0:
                current = 1
            result += current * value
            current = 0
        else:
            current = value
    result += current
    return result


def parse_chapters(text: str, book_id: str = "") -> List[ParentChunk]:
    """解析正文文本，按章回切分为父块列表

    参数:
        text: 小说正文内容（已去除文件头）
        book_id: 关联的小说ID

    返回:
        父块列表，每个父块对应一个章节
    """
    matches = list(_CHAPTER_PATTERN.finditer(text))

    if not matches:
        # 未找到章回标记，整个文本作为一个父块
        return [ParentChunk(
            book_id=book_id,
            chapter_number=1,
            title="全文",
            content=text.strip(),
        )]

    parents = []
    for i, match in enumerate(matches):
        # 解析章节编号
        chapter_number = cn_to_arabic(match.group(1))

        # 解析章节标题
        title_text = match.group(2).strip()
        title = f"第{chapter_number}回 {title_text}" if title_text else f"第{chapter_number}回"

        # 正文范围：当前标题行结束到下一个标题行开始
        content_start = match.end()
        content_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        content = text[content_start:content_end].strip()

        parents.append(ParentChunk(
            book_id=book_id,
            chapter_number=chapter_number,
            title=title,
            content=content,
        ))

    return parents
