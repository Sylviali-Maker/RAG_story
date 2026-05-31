"""检索流水线模块"""
# 串联：向量化 → 向量检索 → Rerank 重排 → 查父块映射

import os
import json
from typing import List, Dict
from pymilvus import MilvusClient
from rag_personal.embedder import Embedder
from rag_personal.milvus_lite.store import search
from .reranker import Reranker
from rag_personal.logger import get_logger

logger = get_logger("pipeline")

# 默认配置
_DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "rag_personal", "milvus_lite", "mydb.db",
)
_DEFAULT_COLLECTION = "child_chunks"
_DEFAULT_PARENT_MAP = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "parent_map.json",
)


class RetrievePipeline:
    """RAG 检索流水线"""

    def __init__(
        self,
        db_path: str = None,
        collection: str = None,
        parent_map_path: str = None,
        embedder: Embedder = None,
        reranker: Reranker = None,
    ):
        """初始化检索流水线

        参数:
            db_path: Milvus 数据库路径
            collection: 集合名称
            parent_map_path: parent_map.json 文件路径
            embedder: Embedder 实例（可选，不传则自动创建）
            reranker: Reranker 实例（可选，不传则自动创建）
        """
        # 数据库路径
        self.db_path = db_path or _DEFAULT_DB_PATH
        self.collection = collection or _DEFAULT_COLLECTION

        # 加载 Embedder
        if embedder is not None:
            self.embedder = embedder
        else:
            logger.info("加载 Embedder 模型...")
            self.embedder = Embedder()

        # 加载 Reranker
        if reranker is not None:
            self.reranker = reranker
        else:
            logger.info("加载 Reranker 模型...")
            self.reranker = Reranker()

        # 连接 Milvus
        self.client = MilvusClient(self.db_path)

        # 加载集合（search 前必须 load）
        self.client.load_collection(self.collection)
        logger.info(f"集合 '{self.collection}' 已加载")

        # 加载 parent_map
        parent_map_path = parent_map_path or _DEFAULT_PARENT_MAP
        self.parent_map = self._load_parent_map(parent_map_path)

        logger.info("检索流水线初始化完成")

    def _load_parent_map(self, path: str) -> Dict:
        """加载 parent_map.json

        参数:
            path: JSON 文件路径

        返回:
            parent_id → {title, content} 映射字典

        异常:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON 格式错误
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            logger.info(f"加载 parent_map: {len(data)} 条")
            return data
        except FileNotFoundError:
            raise FileNotFoundError(f"parent_map.json 不存在: {path}")
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(f"parent_map.json 格式错误: {e}")

    def retrieve(
        self,
        query: str,
        top_k_initial: int = 5,
        top_k_rerank: int = 2,
    ) -> List[Dict]:
        """完整检索流程

        参数:
            query: 用户查询
            top_k_initial: 向量检索初始返回数量
            top_k_rerank: Rerank 后最终返回数量

        返回:
            列表，每项为 {"title": 章节标题, "content": 父块全文, "score": 相关性分数}

        异常:
            ValueError: query 为空
            RuntimeError: 检索失败
        """
        if not query or not query.strip():
            raise ValueError("查询内容不能为空")

        # ① 向量化 query
        logger.info(f"[1/4] 向量化 query: {query[:50]}...")
        query_vec = self.embedder.encode([query.strip()])
        query_vector = query_vec[0].tolist()

        # ② 向量检索子块
        logger.info(f"[2/4] 向量检索 top-{top_k_initial}...")
        hits = search(self.client, self.collection, query_vector, top_k=top_k_initial)
        if not hits:
            logger.warning("向量检索无结果")
            return []

        # ③ Rerank 重排
        logger.info(f"[3/4] Rerank 重排 top-{top_k_rerank}...")
        passages = [hit["text"] for hit in hits]
        reranked = self.reranker.rerank(query, passages, top_k=top_k_rerank)

        # ④ 查 parent_map 去重获取父块内容
        logger.info("[4/4] 查 parent_map 获取父块内容...")
        seen_parents = set()
        results = []
        for idx, score in reranked:
            hit = hits[idx]
            pid = hit["parent_id"]
            if pid in seen_parents:
                continue
            seen_parents.add(pid)

            # 从 parent_map 获取父块内容
            if pid in self.parent_map:
                parent_info = self.parent_map[pid]
                results.append({
                    "title": parent_info["title"],
                    "content": parent_info["content"],
                    "score": float(score),
                })
            else:
                logger.warning(f"parent_id {pid} 不在 parent_map 中，跳过")

        logger.info(f"检索完成: 返回 {len(results)} 个父块")
        return results
