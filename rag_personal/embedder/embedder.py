"""Embedding 模块"""
# 使用 FlagEmbedding 的 BGEM3FlagModel 加载 bge-m3 模型，批量生成向量

import os
from typing import List, Optional
import numpy as np
from FlagEmbedding import BGEM3FlagModel
from rag_personal.logger import get_logger

logger = get_logger("embedder")

# 默认模型本地路径（通过 ModelScope 下载）
_DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models", "BAAI", "bge-m3",
)


class Embedder:
    """bge-m3 向量编码器"""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = "cpu",
        use_fp16: bool = False,
        bits: int = 8,
    ):
        """初始化模型

        参数:
            model_name: 模型路径，默认使用本地下载的 bge-m3
            device: 运行设备，默认 cpu
            use_fp16: 是否使用半精度
            bits: 量化位数（8 或 16），8bit 可显著降低内存占用

        异常:
            FileNotFoundError: 模型路径不存在
            RuntimeError: 模型加载失败
        """
        if model_name is None:
            model_name = _DEFAULT_MODEL_PATH

        # 检查模型路径是否存在
        if not os.path.exists(model_name):
            raise FileNotFoundError(f"模型路径不存在: {model_name}")

        try:
            self.model = BGEM3FlagModel(
                model_name,
                device=device,
                use_fp16=use_fp16,
                bits=bits,
            )
        except Exception as e:
            raise RuntimeError(f"模型加载失败: {e}")

    def encode(
        self,
        texts: List[str],
        batch_size: int = 128,
        max_length: int = 8192,
    ) -> np.ndarray:
        """批量编码文本为向量（带进度日志）

        参数:
            texts: 文本列表
            batch_size: 批处理大小
            max_length: 最大 token 长度

        返回:
            numpy 数组，形状为 (文本数量, 向量维度)
        """
        # 空列表直接返回空数组
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        all_vecs = []
        total = len(texts)
        for i in range(0, total, batch_size):
            batch = texts[i:i + batch_size]
            result = self.model.encode(
                batch,
                batch_size=len(batch),
                max_length=max_length,
            )
            all_vecs.append(result["dense_vecs"])
            done = min(i + batch_size, total)
            logger.info(f"  向量化进度: {done}/{total} ({done * 100 // total}%)")
        return np.vstack(all_vecs)

    def encode_chunks(self, child_chunks, batch_size: int = 128) -> np.ndarray:
        """对 ChildChunk 列表批量生成向量

        参数:
            child_chunks: ChildChunk 对象列表
            batch_size: 批处理大小

        返回:
            numpy 数组，形状为 (子块数量, 向量维度)
        """
        texts = [chunk.text for chunk in child_chunks]
        return self.encode(texts, batch_size=batch_size)
