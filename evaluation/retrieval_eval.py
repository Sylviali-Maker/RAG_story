"""检索层评估模块"""
# 评估向量检索的召回率和精确率

from typing import List, Set, Dict
from rag_personal.logger import get_logger

logger = get_logger("retrieval_eval")


class RetrievalEvaluator:
    """检索层评估器：计算召回率和精确率"""

    def evaluate_single(
        self,
        retrieved_parent_ids: List[str],
        expected_parent_ids: List[str],
    ) -> Dict:
        """评估单条查询的检索质量

        参数:
            retrieved_parent_ids: 系统检索到的 parent_id 列表（去重后）
            expected_parent_ids: 标准答案中的 parent_id 列表

        返回:
            包含 precision、recall、f1 和命中的 parent_id
        """
        retrieved_set = set(retrieved_parent_ids)
        expected_set = set(expected_parent_ids)

        # 命中集合
        hits = retrieved_set & expected_set

        # 精确率：检索到的相关数 / 检索总数
        precision = len(hits) / len(retrieved_set) if retrieved_set else 0.0

        # 召回率：检索到的相关数 / 标准总数
        recall = len(hits) / len(expected_set) if expected_set else 0.0

        # F1 分数
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "hits": list(hits),
            "retrieved_count": len(retrieved_set),
            "expected_count": len(expected_set),
            "hit_count": len(hits),
        }

    def evaluate_batch(
        self,
        results: List[Dict],
    ) -> Dict:
        """批量评估多条查询的检索质量

        参数:
            results: 列表，每项为 {"retrieved_parent_ids": [...], "expected_parent_ids": [...]}

        返回:
            汇总指标：平均 precision、recall、f1，及每条详情
        """
        details = []
        total_precision = 0.0
        total_recall = 0.0
        total_f1 = 0.0

        for i, item in enumerate(results):
            detail = self.evaluate_single(
                item["retrieved_parent_ids"],
                item["expected_parent_ids"],
            )
            detail["query_index"] = i
            details.append(detail)
            total_precision += detail["precision"]
            total_recall += detail["recall"]
            total_f1 += detail["f1"]

        n = len(results)
        summary = {
            "avg_precision": round(total_precision / n, 4) if n else 0.0,
            "avg_recall": round(total_recall / n, 4) if n else 0.0,
            "avg_f1": round(total_f1 / n, 4) if n else 0.0,
            "total_queries": n,
            "details": details,
        }

        logger.info(
            f"检索评估完成: {n} 条查询, "
            f"平均精确率={summary['avg_precision']:.4f}, "
            f"平均召回率={summary['avg_recall']:.4f}, "
            f"平均F1={summary['avg_f1']:.4f}"
        )

        return summary
