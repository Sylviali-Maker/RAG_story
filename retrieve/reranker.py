"""Rerank 模型模块"""
# 加载 bge-reranker-v2-m3，对检索结果重排

import os
from typing import List, Tuple
from FlagEmbedding import FlagReranker
from rag_personal.logger import get_logger

logger = get_logger("reranker")

# 默认 Rerank 模型路径（通过 ModelScope 下载）
_DEFAULT_RERANKER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "BAAI", "bge-reranker-v2-m3",
)


class Reranker:
    """bge-reranker-v2-m3 重排模型"""

    def __init__(
        self,
        model_name: str = None,
        device: str = "cpu",
        use_fp16: bool = False,
    ):
        """加载 Rerank 模型

        参数:
            model_name: 模型路径，默认使用本地下载的 bge-reranker-v2-m3
            device: 运行设备，默认 cpu
            use_fp16: 是否使用半精度（GPU 推荐开启）

        异常:
            FileNotFoundError: 模型路径不存在
            RuntimeError: 模型加载失败
        """
        if model_name is None:
            model_name = _DEFAULT_RERANKER_PATH

        # 检查模型路径是否存在
        if not os.path.exists(model_name):
            raise FileNotFoundError(f"Rerank 模型路径不存在: {model_name}")

        try:
            self.model = FlagReranker(model_name, device=device, use_fp16=use_fp16)
            logger.info(f"Rerank 模型加载成功: {model_name}")
        except Exception as e:
            raise RuntimeError(f"Rerank 模型加载失败: {e}")

    def rerank(
        self,
        query: str,
        passages: List[str],
        top_k: int = 2,
    ) -> List[Tuple[int, float]]:
        """对候选子块重排，返回 top_k 结果

        参数:
            query: 用户查询
            passages: 候选子块文本列表
            top_k: 返回的重排结果数量

        返回:
            列表，每项为 (原始索引, 相关性分数)，按分数降序排列

        异常:
            ValueError: passages 为空
        """
        if not passages:
            raise ValueError("候选子块列表不能为空")

        # 构建 query-passage 对
        pairs = [[query, p] for p in passages]

        # 计算相关性分数
        scores = self.model.compute_score(pairs)

        # 按分数降序排序，取 top_k
        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        result = indexed_scores[:top_k]
        logger.info(f"Rerank 完成: {len(passages)} 条 → top-{top_k}, 最高分={result[0][1]:.4f}")

        return result
