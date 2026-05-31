"""RAG 在线查询模块"""
# 提供 query_rag 一站式查询入口

from .pipeline import RetrievePipeline
from .llm import call_bailian, build_prompt


def query_rag(
    question: str,
    pipeline: RetrievePipeline = None,
    top_k_rerank: int = 2,
    model: str = None,
) -> dict:
    """一站式 RAG 查询

    参数:
        question: 用户问题
        pipeline: RetrievePipeline 实例（可选，不传则自动创建）
        top_k_rerank: Rerank 后返回的父块数量
        model: 百炼模型名称（可选，不传则从 config.json 读取）

    返回:
        {"answer": 模型回答, "references": 参考的父块列表}
    """
    # 初始化流水线
    if pipeline is None:
        pipeline = RetrievePipeline()

    # 检索
    parent_chunks = pipeline.retrieve(question, top_k_rerank=top_k_rerank)

    if not parent_chunks:
        return {
            "answer": "抱歉，未找到相关参考内容，无法回答该问题。",
            "references": [],
        }

    # 调用 LLM 生成回答
    answer = call_bailian(question, parent_chunks, model=model)

    return {
        "answer": answer,
        "references": parent_chunks,
    }


__all__ = ["RetrievePipeline", "call_bailian", "build_prompt", "query_rag"]
