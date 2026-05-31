# -*- coding: utf-8 -*-
"""RAG 评估运行脚本"""
# 运行检索层、生成层、匹配度三层评估

import sys
import os
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from evaluation import EvalRunner


def main():
    parser = argparse.ArgumentParser(description="运行 RAG 评估")
    parser.add_argument(
        "--dataset",
        default=None,
        help="评估数据集路径（默认 evaluation/eval_dataset.json）",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Rerank 后返回的父块数量",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="跳过生成层评估（节省 LLM 调用）",
    )
    parser.add_argument(
        "--skip-match",
        action="store_true",
        help="跳过匹配度评估（节省 LLM 调用）",
    )
    args = parser.parse_args()

    print("启动 RAG 评估系统...")
    runner = EvalRunner()

    report = runner.run(
        dataset_path=args.dataset,
        top_k_rerank=args.top_k,
        eval_generation=not args.skip_generation,
        eval_match=not args.skip_match,
    )

    # 保存报告
    import json
    output_path = os.path.join(PROJECT_ROOT, "evaluation", "eval_report.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n评估报告已保存: {output_path}")


if __name__ == "__main__":
    main()
