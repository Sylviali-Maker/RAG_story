"""评估运行器"""
# 串联检索层、生成层、匹配度三层评估，输出完整报告

import os
import json
from typing import List, Dict
from rag_personal.logger import get_logger
from retrieve.pipeline import RetrievePipeline
from retrieve.llm import call_bailian
from .retrieval_eval import RetrievalEvaluator
from .generation_eval import GenerationEvaluator
from .match_eval import MatchEvaluator

logger = get_logger("eval_runner")

# 默认评估数据集路径
_DEFAULT_DATASET = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "eval_dataset.json",
)


class EvalRunner:
    """RAG 评估运行器"""

    def __init__(self, pipeline: RetrievePipeline = None):
        """初始化评估器

        参数:
            pipeline: RetrievePipeline 实例（可选）
        """
        # 初始化检索流水线
        if pipeline is not None:
            self.pipeline = pipeline
        else:
            logger.info("初始化检索流水线...")
            self.pipeline = RetrievePipeline()

        # 初始化三层评估器
        self.retrieval_eval = RetrievalEvaluator()
        self.generation_eval = GenerationEvaluator()
        self.match_eval = MatchEvaluator()

    def _load_dataset(self, dataset_path: str = None) -> List[Dict]:
        """加载评估数据集

        参数:
            dataset_path: 数据集文件路径

        返回:
            评估数据集列表
        """
        path = dataset_path or _DEFAULT_DATASET
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"评估数据集不存在: {path}")

    def run(
        self,
        dataset_path: str = None,
        top_k_rerank: int = 2,
        eval_generation: bool = True,
        eval_match: bool = True,
    ) -> Dict:
        """运行完整评估流程

        参数:
            dataset_path: 评估数据集路径
            top_k_rerank: Rerank 后返回的父块数量
            eval_generation: 是否评估生成层（需要调用 LLM，耗时较长）
            eval_match: 是否评估匹配度（需要调用 LLM，耗时较长）

        返回:
            完整评估报告
        """
        # 加载数据集
        dataset = self._load_dataset(dataset_path)
        logger.info(f"加载评估数据集: {len(dataset)} 条")

        # 第一步：运行检索并收集结果
        logger.info("=" * 40)
        logger.info("第一步：运行检索...")
        logger.info("=" * 40)

        retrieval_items = []
        full_results = []

        for i, item in enumerate(dataset):
            query = item["query"]
            expected_pids = item.get("expected_parent_ids", [])
            expected_keywords = item.get("expected_keywords", [])

            logger.info(f"[{i + 1}/{len(dataset)}] 查询: {query}")

            # 运行检索
            parent_chunks = self.pipeline.retrieve(query, top_k_rerank=top_k_rerank)

            # 提取检索到的 parent_id（去重）
            retrieved_pids = []
            context_parts = []
            for chunk in parent_chunks:
                # 从 parent_map 反查 parent_id（因为返回结果中没有 parent_id）
                for pid, info in self.pipeline.parent_map.items():
                    if info["title"] == chunk["title"] and pid not in retrieved_pids:
                        retrieved_pids.append(pid)
                        break
                context_parts.append(f"【{chunk['title']}】\n{chunk['content']}")

            context = "\n\n".join(context_parts)

            # 检索层评估
            retrieval_items.append({
                "retrieved_parent_ids": retrieved_pids,
                "expected_parent_ids": expected_pids,
            })

            full_results.append({
                "query": query,
                "expected_parent_ids": expected_pids,
                "expected_keywords": expected_keywords,
                "retrieved_parent_ids": retrieved_pids,
                "parent_chunks": parent_chunks,
                "context": context,
            })

        # 汇总检索层评估
        retrieval_report = self.retrieval_eval.evaluate_batch(retrieval_items)

        # 第二步：生成层评估（可选）
        generation_report = None
        if eval_generation:
            logger.info("=" * 40)
            logger.info("第二步：生成层评估...")
            logger.info("=" * 40)

            generation_items = []
            for r in full_results:
                if not r["parent_chunks"]:
                    # 无检索结果，跳过生成评估
                    continue

                # 调用 LLM 生成回答
                try:
                    answer = call_bailian(r["query"], r["parent_chunks"])
                    r["answer"] = answer
                    generation_items.append({
                        "query": r["query"],
                        "answer": answer,
                        "context": r["context"],
                    })
                except Exception as e:
                    logger.error(f"生成回答失败: {e}")
                    r["answer"] = None

            if generation_items:
                generation_report = self.generation_eval.evaluate_batch(generation_items)

        # 第三步：匹配度评估（可选）
        match_report = None
        if eval_match:
            logger.info("=" * 40)
            logger.info("第三步：匹配度评估...")
            logger.info("=" * 40)

            match_items = []
            for r in full_results:
                if r.get("answer"):
                    match_items.append({
                        "query": r["query"],
                        "answer": r["answer"],
                    })

            if match_items:
                match_report = self.match_eval.evaluate_batch(match_items)

        # 汇总报告
        report = {
            "retrieval": retrieval_report,
            "generation": generation_report,
            "match": match_report,
            "total_queries": len(dataset),
            "details": full_results,
        }

        # 输出报告
        self._print_report(report)

        return report

    def _print_report(self, report: Dict):
        """打印评估报告

        参数:
            report: 评估报告
        """
        print()
        print("=" * 60)
        print("  RAG 评估报告")
        print("=" * 60)

        # 检索层
        ret = report["retrieval"]
        print(f"\n【检索层评估】")
        print(f"  平均精确率: {ret['avg_precision']:.4f}")
        print(f"  平均召回率: {ret['avg_recall']:.4f}")
        print(f"  平均 F1:    {ret['avg_f1']:.4f}")

        # 生成层
        gen = report.get("generation")
        if gen:
            print(f"\n【生成层评估】")
            for dim, info in gen["dim_averages"].items():
                print(f"  {info['name']}: {info['avg_score']:.2f}/5")
            print(f"  总平均分: {gen['overall_avg_score']:.2f}/5")

        # 匹配度
        mat = report.get("match")
        if mat:
            print(f"\n【匹配度评估】")
            for dim, info in mat["dim_averages"].items():
                print(f"  {info['name']}: {info['avg_score']:.2f}/5")
            print(f"  总平均分: {mat['overall_avg_score']:.2f}/5")

        # 总体
        print(f"\n{'=' * 60}")
        print(f"  总查询数: {report['total_queries']}")
        if gen and mat:
            overall = (ret["avg_f1"] + gen["overall_avg_score"] / 5 + mat["overall_avg_score"] / 5) / 3
            print(f"  综合得分: {overall:.4f}")
        print("=" * 60)
