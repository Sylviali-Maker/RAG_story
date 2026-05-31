"""匹配度评估模块"""
# 评估回答是否贴合用户提问，检测答非所问和内容冗余

import json
from typing import List, Dict
import requests
from rag_personal.logger import get_logger
from retrieve.llm import _load_config

logger = get_logger("match_eval")

# 匹配度评估维度
_MATCH_DIMENSIONS = {
    "relevance": {
        "name": "相关性",
        "prompt": (
            "请评估以下回答是否切题，是否直接回应了用户的问题。\n"
            "评分标准：1-5分，5分为完全切题，1分为答非所问。\n\n"
            "问题：{query}\n\n回答：{answer}\n\n"
            "请直接输出 JSON 格式：{{\"score\": 分数, \"reason\": \"评分理由\"}}"
        ),
    },
    "redundancy": {
        "name": "冗余度",
        "prompt": (
            "请评估以下回答是否存在冗余内容——即与问题无关的废话、重复表述、或过度展开。\n"
            "评分标准：1-5分，5分为精炼无冗余，1分为大量废话。\n\n"
            "问题：{query}\n\n回答：{answer}\n\n"
            "请直接输出 JSON 格式：{{\"score\": 分数, \"redundant_parts\": [\"冗余内容1\"], \"reason\": \"评分理由\"}}"
        ),
    },
    "conciseness": {
        "name": "简洁度",
        "prompt": (
            "请评估以下回答是否简洁高效，信息密度是否足够高。\n"
            "评分标准：1-5分，5分为简洁高效，1分为啰嗦低效。\n\n"
            "问题：{query}\n\n回答：{answer}\n\n"
            "请直接输出 JSON 格式：{{\"score\": 分数, \"reason\": \"评分理由\"}}"
        ),
    },
}


class MatchEvaluator:
    """匹配度评估器：用 LLM 评判回答与问题的匹配程度"""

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

            # 尝试解析 JSON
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
        dimensions: List[str] = None,
    ) -> Dict:
        """评估单条回答的匹配度

        参数:
            query: 用户问题
            answer: 模型回答
            dimensions: 要评估的维度列表，默认全部

        返回:
            各维度评分和总分
        """
        if dimensions is None:
            dimensions = list(_MATCH_DIMENSIONS.keys())

        results = {}
        total_score = 0.0

        for dim in dimensions:
            if dim not in _MATCH_DIMENSIONS:
                logger.warning(f"未知评估维度: {dim}，跳过")
                continue

            dim_info = _MATCH_DIMENSIONS[dim]
            prompt = dim_info["prompt"].format(query=query, answer=answer)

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
        """批量评估多条回答的匹配度

        参数:
            items: 列表，每项为 {"query": ..., "answer": ...}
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

        logger.info(f"匹配度评估完成: {len(items)} 条, 总平均分={overall_avg:.2f}/5")

        return summary
