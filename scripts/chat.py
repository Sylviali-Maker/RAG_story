# -*- coding: utf-8 -*-
"""RAG 问答命令行接口"""
# 接收用户输入 Query，调用 query_rag 生成回答

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from retrieve import query_rag, RetrievePipeline


def main():
    """命令行问答循环"""
    print("=" * 50)
    print("  金庸小说 RAG 问答系统")
    print("  输入问题开始对话，输入 q 退出")
    print("=" * 50)

    # 初始化流水线（只加载一次模型）
    print("\n正在加载模型，请稍候...")
    pipeline = RetrievePipeline()
    print("模型加载完成！\n")

    # 问答循环
    while True:
        try:
            query = input("你的问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not query or query.lower() == "q":
            print("再见！")
            break

        try:
            result = query_rag(query, pipeline=pipeline)

            # 输出回答
            print(f"\n回答:\n{result['answer']}")

            # 输出参考
            print(f"\n参考来源:")
            for i, ref in enumerate(result["references"], 1):
                print(f"  {i}. {ref['title']} (相关度: {ref['score']:.4f})")
            print()

        except Exception as e:
            print(f"\n出错了: {e}\n")


if __name__ == "__main__":
    main()
