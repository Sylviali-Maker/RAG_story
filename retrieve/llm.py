"""百炼 API 调用模块"""
# 拼接 Query + 父块 Content，调用百炼 API 生成回答

import os
import json
from typing import List, Dict
import requests
from rag_personal.logger import get_logger

logger = get_logger("llm")

# 配置文件路径（项目根目录 config.json）
_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config.json",
)


def _load_config() -> Dict:
    """加载配置文件

    返回:
        配置字典

    异常:
        FileNotFoundError: 配置文件不存在
    """
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"配置文件不存在: {_CONFIG_PATH}，请创建 config.json")


def build_prompt(query: str, parent_chunks: List[Dict], max_context_chars: int = 12000) -> List[Dict]:
    """构建 OpenAI 格式的 messages

    参数:
        query: 用户查询
        parent_chunks: 父块列表，每项包含 title 和 content
        max_context_chars: 参考内容最大字符数（防止超长输入）

    返回:
        OpenAI 格式的 messages 列表
    """
    # 拼接参考内容（带长度限制）
    context_parts = []
    total_chars = 0
    for i, chunk in enumerate(parent_chunks, 1):
        content = chunk["content"]
        # 如果加上这段会超长，截断
        if total_chars + len(content) > max_context_chars:
            remaining = max_context_chars - total_chars
            if remaining > 200:
                content = content[:remaining] + "...(已截断)"
            else:
                break
        context_parts.append(f"【参考片段 {i}：{chunk['title']}】\n{content}")
        total_chars += len(content)
    context = "\n\n".join(context_parts)

    # 构建 messages
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个金庸小说问答助手。请根据提供的参考内容回答用户问题。\n"
                "要求：\n"
                "1. 仅根据参考内容作答，不要编造信息\n"
                "2. 如果参考内容中没有相关信息，请如实告知\n"
                "3. 回答要准确、简洁、有条理"
            ),
        },
        {
            "role": "user",
            "content": f"参考内容：\n{context}\n\n问题：{query}",
        },
    ]

    return messages


def call_bailian(
    query: str,
    parent_chunks: List[Dict],
    api_key: str = None,
    model: str = None,
) -> str:
    """调用百炼 API 生成回答

    参数:
        query: 用户查询
        parent_chunks: 父块列表，每项包含 title 和 content
        api_key: 百炼 API Key（可选，不传则从 config.json 读取）
        model: 模型名称（可选，不传则从 config.json 读取）

    返回:
        模型生成的回答文本

    异常:
        ValueError: api_key 为空或 parent_chunks 为空
        RuntimeError: API 调用失败
    """
    if not parent_chunks:
        raise ValueError("父块内容不能为空")

    # 从配置文件读取 API Key 和模型
    config = _load_config()
    api_key = api_key or config.get("bailian_api_key")
    model = model or config.get("bailian_model", "qwen-max")
    url = config.get("bailian_url", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")

    if not api_key:
        raise ValueError("API Key 不能为空，请在 config.json 中配置 bailian_api_key")

    messages = build_prompt(query, parent_chunks)

    # 请求头
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # 请求体
    body = {
        "model": model,
        "messages": messages,
    }

    logger.info(f"调用百炼 API: model={model}, parent_chunks={len(parent_chunks)}")

    try:
        response = requests.post(
            url,
            headers=headers,
            json=body,
            timeout=60,
        )
        response.raise_for_status()
        result = response.json()

        # 提取回答
        answer = result["choices"][0]["message"]["content"]
        logger.info(f"百炼 API 返回成功, 回答长度={len(answer)}")
        return answer

    except requests.exceptions.Timeout:
        raise RuntimeError("百炼 API 调用超时（60秒）")
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"百炼 API HTTP 错误: {e.response.status_code} - {e.response.text}")
    except (KeyError, IndexError) as e:
        raise RuntimeError(f"百炼 API 返回格式异常: {e}")
    except Exception as e:
        raise RuntimeError(f"百炼 API 调用失败: {e}")
