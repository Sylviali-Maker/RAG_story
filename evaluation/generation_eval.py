"""生成层评估模块"""
# 用 LLM 评判回答的准确性、完整性、逻辑通顺度，检测幻觉

import json
from typing import List, Dict
import requests
from rag_personal.logger import get_logger
from retrieve.llm import _load_config

logger = get_logger("generation_eval")

# 评估维度
_EVAL_DIMENSIONS = {
    "accuracy": {
        "name": "准确性",
        "prompt": (
            "请评估以下回答是否准确地基于参考内容，是否存在与参考内容矛盾的事实。\n"
            "评分标准：1-5分，5分为完全准确，1分为严重失实。\n\n"
            "参考内容：\n{context}\n\n问题：{query}\n\n回答：{answer}\n\n"
            "请直接输出 JSON 格式：{{\"score\": 分数, \"reason\": \"评分理由\"}}"
        ),
    },
    "completeness": {
        "name": "完整性",
        "prompt": (
            "请评估以下回答是否完整覆盖了问题所需信息，是否遗漏了参考内容中的关键信息。\n"
            "评分标准：1-5分，5分为完全覆盖，1分为严重遗漏。\n\n"
            "参考内容：\n{context}\n\n问题：{query}\n\n回答：{answer}\n\n"
            "请直接输出 JSON 格式：{{\"score\": 分数, \"reason\": \"评分理由\"}}"
        ),
    },
    "fluency": {
        "name": "逻辑通顺度",
        "prompt": (
            "请评估以下回答的逻辑是否通顺、条理是否清晰、表达是否流畅。\n"
            "评分标准：1-5分，5分为逻辑严密表达流畅，1分为逻辑混乱难以理解。\n\n"
            "问题：{query}\n\n回答：{answer}\n\n"
            "请直接输出 JSON 格式：{{\"score\": 分数, \"reason\": \"评分理由\"}}"
        ),
    },
    "hallucination": {
        "name": "幻觉检测",
        "prompt": (
            "请检查以下回答中是否存在「幻觉」——即回答中包含了参考内容中没有的信息或与参考内容矛盾的事实。\n"
            "评分标准：1-5分，5分为完全无幻觉（所有信息都有参考依据），1分为严重幻觉（大部分内容无依据）。\n\n"
            "参考内容：\n{context}\n\n问题：{query}\n\n回答：{answer}\n\n"
            "请直接输出 JSON 格式：{{\"score\": 分数, \"hallucinated_claims\": [\"幻觉内容1\", \"幻觉内容2\"], \"reason\": \"评分理由\"}}"
        ),
    },
}


class GenerationEvaluator:
    """生成层评估器：用 LLM 评判回答质量"""

    def __init__(self):
        """加载配置"""
        self.config = _load_config()
        self.api_key = self.config.get("bailian_api_key")
        self.model = self.config.get("bailian_model", "qwen-max")
        self.url = self.config.get(
            "bailian_url",
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        )

    def _call_llm_judge(self, prompt: str) -> Dict:
        """调用 LLM 作为评判者

        参数:
            prompt: 评判 prompt

        返回:
            解析后的 JSON 结果
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是一个严格的文本质量评估专家。"
                        "请严格按照要求评估，只输出 JSON，不要输出其他内容。"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }

        try:
            response = requests.post(self.url, headers=headers, json=body, timeout=60)
            response.raise_for_status()
            result = response.json()
            text = result["choices"][0]["message"]["content"]

            # 尝试解析 JSON（处理 markdown 代码块包裹的情况）
            text = text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
                if text.endswith("```"):
                    text = text[:text.rfind("```")]
            return json.loads(text)
        except Exception as e:
            logger.error(f"LLM 评判调用失败: {e}")
            return {"score": 0, "reason": f"评估失败: {e}"}

    def evaluate_single(
        self,
        query: str,
        answer: str,
        context: str,
        dimensions: List[str] = None,
    ) -> Dict:
        """评估单条回答的生成质量

        参数:
            query: 用户问题
            answer: 模型回答
            context: 参考内容（父块全文拼接）
            dimensions: 要评估的维度列表，默认全部

        返回:
            各维度评分和总分
        """
        if dimensions is None:
            dimensions = list(_EVAL_DIMENSIONS.keys())

        results = {}
        total_score = 0.0

        for dim in dimensions:
            if dim not in _EVAL_DIMENSIONS:
                logger.warning(f"未知评估维度: {dim}，跳过")
                continue

            dim_info = _EVAL_DIMENSIONS[dim]
            prompt = dim_info["prompt"].format(
                query=query,
                answer=answer,
                context=context,
            )

            logger.info(f"  评估维度: {dim_info['name']}...")
            result = self._call_llm_judge(prompt)
            score = result.get("score", 0)
            total_score += score
            results[dim] = {
                "name": dim_info["name"],
                "score": score,
                "detail": result,
            }

        avg_score = total_score / len(results) if results else 0.0

        return {
            "dimensions": results,
            "avg_score": round(avg_score, 2),
        }

    def evaluate_batch(
        self,
        items: List[Dict],
        dimensions: List[str] = None,
    ) -> Dict:
        """批量评估多条回答

        参数:
            items: 列表，每项为 {"query": ..., "answer": ..., "context": ...}
            dimensions: 要评估的维度

        返回:
            汇总指标和每条详情
        """
        details = []
        dim_totals = {}

        for i, item in enumerate(items):
            logger.info(f"评估第 {i + 1}/{len(items)} 条...")
            detail = self.evaluate_single(
                query=item["query"],
                answer=item["answer"],
                context=item["context"],
                dimensions=dimensions,
            )
            detail["query_index"] = i
            details.append(detail)

            # 累计各维度分数
            for dim, dim_result in detail["dimensions"].items():
                if dim not in dim_totals:
                    dim_totals[dim] = {"name": dim_result["name"], "total": 0.0, "count": 0}
                dim_totals[dim]["total"] += dim_result["score"]
                dim_totals[dim]["count"] += 1

        # 计算各维度平均分
        dim_avgs = {}
        for dim, info in dim_totals.items():
            dim_avgs[dim] = {
                "name": info["name"],
                "avg_score": round(info["total"] / info["count"], 2) if info["count"] else 0.0,
            }

        overall_avg = (
            sum(d["avg_score"] for d in dim_avgs.values()) / len(dim_avgs)
            if dim_avgs else 0.0
        )

        summary = {
            "dim_averages": dim_avgs,
            "overall_avg_score": round(overall_avg, 2),
            "total_items": len(items),
            "details": details,
        }

        logger.info(f"生成层评估完成: {len(items)} 条, 总平均分={overall_avg:.2f}/5")

        return summary
