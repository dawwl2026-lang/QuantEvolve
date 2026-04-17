"""
Crossover operator for trajectory-level evolution (A-share edition).

Combines the best steps from two parent trajectories into a child.
"""

import json
from typing import List, Optional, Tuple

from loguru import logger

from quantevolve.evolution.trajectory import Trajectory
from quantevolve.llm.client import LLMClient
from quantevolve.realization.operator_library import get_operator_catalog_text


CROSSOVER_SYSTEM = """你是一位资深A股量化研究员，将两个alpha因子的最佳部分组合成新因子。
父代A优势：{a_strengths} | 父代B优势：{b_strengths}
A股特性：T+1制度、涨跌停板、换手率数据可用。
可用算子：ts_mean/std/max/min/rank/corr/delta/delay/ret/sum/skew/kurt/zscore/ema(x,w), cs_rank/zscore/demean(x), add/sub/mul/div(x,y), log/abs/sign(x)
数据：open,high,low,close,volume,amount,turnover (DataFrame: 日期×股票)
输出JSON：
{{
  "reasoning": "组合思路",
  "hypothesis": {{"name":"","category":"","time_horizon":"","description":"","expected_mechanism":"","key_operators":[]}},
  "expression": "符号表达式",
  "code": "def compute_factor(open, high, low, close, volume, amount, turnover):\\n    ..."
}}"""

CROSSOVER_USER = """父代A (总分: {a_score:.2f}):
- 假设: {a_hypothesis}
- 表达式: {a_expression}
- 步骤得分: 假设={a_hyp_r:.2f}, 表达式={a_exp_r:.2f}, 代码={a_code_r:.2f}

父代B (总分: {b_score:.2f}):
- 假设: {b_hypothesis}
- 表达式: {b_expression}
- 步骤得分: 假设={b_hyp_r:.2f}, 表达式={b_exp_r:.2f}, 代码={b_code_r:.2f}

创建一个取两个父代精华的子代因子。结果应该是一个连贯的、可执行的因子，
而不是简单的机械拼接。"""


class CrossoverOperator:
    """Recombine best segments from two parent trajectories."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def crossover(
        self, parent_a: Trajectory, parent_b: Trajectory, generation: int
    ) -> Optional[Trajectory]:
        """Create a child by combining best steps of two parents."""
        logger.info(f"Crossing {parent_a.id} ({parent_a.overall_score:.2f}) "
                     f"× {parent_b.id} ({parent_b.overall_score:.2f})")

        a_rewards = parent_a.step_rewards
        b_rewards = parent_b.step_rewards

        a_strengths, b_strengths = [], []
        for step in ["hypothesis", "expression", "code"]:
            a_r = a_rewards.get(step, 0)
            b_r = b_rewards.get(step, 0)
            if a_r >= b_r:
                a_strengths.append(f"{step} ({a_r:.2f})")
            else:
                b_strengths.append(f"{step} ({b_r:.2f})")

        system = CROSSOVER_SYSTEM.format(
            a_strengths=", ".join(a_strengths) or "无明显优势",
            b_strengths=", ".join(b_strengths) or "无明显优势",
        )

        a_hyp_desc = parent_a.hypothesis.get("description", "") if parent_a.hypothesis else ""
        b_hyp_desc = parent_b.hypothesis.get("description", "") if parent_b.hypothesis else ""

        user = CROSSOVER_USER.format(
            a_score=parent_a.overall_score,
            a_hypothesis=a_hyp_desc,
            a_expression=parent_a.expression,
            a_hyp_r=a_rewards.get("hypothesis", 0),
            a_exp_r=a_rewards.get("expression", 0),
            a_code_r=a_rewards.get("code", 0),
            b_score=parent_b.overall_score,
            b_hypothesis=b_hyp_desc,
            b_expression=parent_b.expression,
            b_hyp_r=b_rewards.get("hypothesis", 0),
            b_exp_r=b_rewards.get("expression", 0),
            b_code_r=b_rewards.get("code", 0),
        )

        try:
            result = self.llm.generate_json_with_system(system, user, temperature=0.8)
        except Exception as e:
            logger.error(f"Crossover LLM call failed: {e}")
            return None

        code = _clean_code(result.get("code", ""))

        child = Trajectory(
            id=f"{parent_a.id}x{parent_b.id}_g{generation}",
            generation=generation,
            parent_ids=[parent_a.id, parent_b.id],
            origin="crossover",
            hypothesis=result.get("hypothesis", parent_a.hypothesis),
            expression=result.get("expression", ""),
            rationale=result.get("reasoning", ""),
            code=code,
        )
        return child

    def select_parents(
        self, population: List[Trajectory], n_pairs: int = 1
    ) -> List[Tuple[Trajectory, Trajectory]]:
        """Select parent pairs via tournament selection."""
        import random

        valid = [t for t in population if t.is_valid and t.overall_score > 0]
        if len(valid) < 2:
            return []

        valid.sort(key=lambda t: t.overall_score, reverse=True)
        pairs = []
        for _ in range(n_pairs):
            candidates = random.sample(valid, min(3, len(valid)))
            candidates.sort(key=lambda t: t.overall_score, reverse=True)
            if len(candidates) >= 2:
                pairs.append((candidates[0], candidates[1]))
        return pairs


def _clean_code(code: str) -> str:
    code = code.strip()
    if code.startswith("```python"):
        code = code[len("```python"):]
    elif code.startswith("```"):
        code = code[3:]
    if code.endswith("```"):
        code = code[:-3]
    lines = code.strip().split("\n")
    lines = [l for l in lines if not l.strip().startswith("import ") and not l.strip().startswith("from ")]
    return "\n".join(lines).strip()
