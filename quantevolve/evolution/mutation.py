"""
Mutation operator for trajectory-level evolution (A-share edition).

Targeted mutation: identify weakest step → LLM fix → new trajectory.
"""

import json
from typing import Optional

from loguru import logger

from quantevolve.evolution.trajectory import Trajectory
from quantevolve.llm.client import LLMClient
from quantevolve.realization.operator_library import get_operator_catalog_text


MUTATION_PROMPTS = {
    "hypothesis": {
        "system": """你是一位资深A股量化研究员。一个因子假设产生了较弱的预测能力。
分析原因并提出修正后的假设。保持相同的大方向但修复核心问题。

考虑A股特有的alpha来源：涨跌停效应、换手率异常、量价背离、板块轮动、
北向资金流向、散户行为模式等。

⚠ 输出约束:
- diagnosis 字段必须 ≤ 200 字, 简明扼要指出根因, 不要长篇大论
- 整个 JSON 响应必须 ≤ 800 tokens, 严禁超长
- 必须是单一有效 JSON 对象, 不要加 markdown 围栏

输出JSON：
{{
  "diagnosis": "原始假设的问题 (≤200字)",
  "revised_hypothesis": {{
    "name": "...", "category": "...", "time_horizon": "...",
    "description": "...", "expected_mechanism": "...", "key_operators": [...]
  }}
}}""",
        "user": """原始假设：
{hypothesis}

表现指标：
- IC: {ic:.4f}, Rank IC: {rank_ic:.4f}
- 夏普比率: {sharpe:.2f}, 年化收益: {annual_return:.2%}

假设步骤得分最低 ({reward:.2f})。核心想法需要修正。
假设有什么问题？应该如何修正？""",
    },

    "expression": {
        "system": """你是一位资深量化开发者。一个因子的算子表达式表现不佳。
假设本身是合理的，但符号表达式没有很好地捕捉假设。

{operator_catalog}

⚠ 输出约束:
- diagnosis 字段必须 ≤ 200 字, 一句话指出最关键的算子组合错误
- revised_expression 应该精简, 总长度 ≤ 300 字符
- 整个 JSON 响应必须 ≤ 1500 tokens
- 必须是单一有效 JSON 对象, 不要加 markdown 围栏

输出JSON：
{{
  "diagnosis": "表达式的问题 (≤200字)",
  "revised_expression": "使用可用算子的新符号表达式 (≤300字符)",
  "revised_code": "def compute_factor(open, high, low, close, volume, amount, turnover):\\n    ..."
}}""",
        "user": """假设：{hypothesis_desc}
原始表达式：{expression}
原始代码：
```python
{code}
```

表现：IC={ic:.4f}, RankIC={rank_ic:.4f}, Sharpe={sharpe:.2f}

表达式步骤得分最低 ({reward:.2f})。算子组合需要改进。
假设是好的——修正它被翻译成算子的方式。""",
    },

    "code": {
        "system": """你是一位资深Python量化开发者。
一个因子的代码实现有bug或效率问题影响了表现。
假设和表达式都是合理的，但代码没有正确实现它们。

修复代码。常见问题：
- 滚动窗口应用不正确
- 前视偏差（使用了未来数据）
- NaN处理问题
- 截面操作的轴向错误（axis=0 vs axis=1）
- shift/lag 的偏移量错误
- 没有正确处理A股的T+1制度

⚠ 输出约束:
- diagnosis 字段必须 ≤ 150 字, 一句话指出bug位置
- 整个 JSON 响应必须 ≤ 1500 tokens
- 必须是单一有效 JSON 对象, 不要加 markdown 围栏

输出JSON：
{{
  "diagnosis": "代码的问题 (≤150字)",
  "revised_code": "def compute_factor(open, high, low, close, volume, amount, turnover):\\n    ..."
}}""",
        "user": """假设：{hypothesis_desc}
表达式：{expression}
原始代码：
```python
{code}
```

表现：IC={ic:.4f}, RankIC={rank_ic:.4f}, Sharpe={sharpe:.2f}

代码步骤得分最低 ({reward:.2f})。实现存在问题。
修复代码，同时保持相同的假设和表达式意图。""",
    },
}


class MutationOperator:
    """Targeted mutation: fix the weakest step of a trajectory."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def mutate(self, trajectory: Trajectory, generation: int) -> Optional[Trajectory]:
        """Create a mutated child trajectory by fixing the weakest step."""
        weakest = trajectory.weakest_step
        logger.info(f"Mutating {trajectory.id} at '{weakest}' "
                     f"(reward={trajectory.step_rewards.get(weakest, 0):.2f})")

        metrics = trajectory.train_metrics
        ic = metrics.get("ic_mean", 0)
        rank_ic = metrics.get("rank_ic_mean", 0)
        sharpe = metrics.get("sharpe", 0)
        annual_return = metrics.get("annual_return", 0)
        reward = trajectory.step_rewards.get(weakest, 0)

        prompts = MUTATION_PROMPTS[weakest]
        system = prompts["system"]
        if "{operator_catalog}" in system:
            system = system.format(operator_catalog=get_operator_catalog_text())

        hypothesis_desc = ""
        if trajectory.hypothesis:
            hypothesis_desc = trajectory.hypothesis.get("description", "")

        # Truncate code to avoid oversized prompts that cause timeouts
        code_truncated = trajectory.code
        if len(code_truncated) > 1500:
            code_truncated = code_truncated[:1500] + "\n    # ... (truncated)"

        user = prompts["user"].format(
            hypothesis=json.dumps(trajectory.hypothesis, ensure_ascii=False) if trajectory.hypothesis else "",
            hypothesis_desc=hypothesis_desc[:300],
            expression=trajectory.expression[:200],
            code=code_truncated,
            ic=ic, rank_ic=rank_ic, sharpe=sharpe, annual_return=annual_return,
            reward=reward,
        )

        try:
            result = self.llm.generate_json_with_system(system, user)
        except Exception as e:
            logger.error(f"Mutation LLM call failed: {e}")
            return None

        child = Trajectory(
            id=f"{trajectory.id}_mut_g{generation}",
            generation=generation,
            parent_ids=[trajectory.id],
            origin="mutation",
        )

        if weakest == "hypothesis":
            child.hypothesis = result.get("revised_hypothesis", trajectory.hypothesis)
            child.expression = ""
            child.code = ""
        elif weakest == "expression":
            child.hypothesis = trajectory.hypothesis
            child.expression = result.get("revised_expression", trajectory.expression)
            child.code = _clean_code(result.get("revised_code", ""))
        elif weakest == "code":
            child.hypothesis = trajectory.hypothesis
            child.expression = trajectory.expression
            child.code = _clean_code(result.get("revised_code", ""))

        return child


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
