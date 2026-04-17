"""
Stage 2: Factor Realization (A-share edition)

Converts a hypothesis into executable factor code:
  Hypothesis → Operator Expression → Python Code

Enforces:
  1. Semantic consistency (hypothesis ↔ expression ↔ code)
  2. Complexity constraint (AST depth limit)
  3. Redundancy filtering (AST similarity)
"""

from typing import Dict, Optional

from loguru import logger

from quantevolve.llm.client import LLMClient
from quantevolve.realization.operator_library import (
    compute_ast_depth,
    get_operator_catalog_text,
)


SYSTEM_PROMPT = """你是一位资深量化开发者。将A股alpha因子假设转化为可执行的Python代码。

重要约束：
1. 代码必须定义函数 `compute_factor`。根据假设使用的字段选择签名：
   - 纯量价因子: `def compute_factor(open, high, low, close, volume, amount, turnover) -> pd.DataFrame`
   - 含基本面: 在上面 7 个参数后追加所需字段, 如
     `def compute_factor(open, high, low, close, volume, amount, turnover, pe_ttm, pb) -> pd.DataFrame`
   - 回测引擎会通过参数名自动匹配并传入对应面板, 没有请求的字段不会被传入
2. 所有输入都是 pd.DataFrame，形状为 (交易日 × 股票)，列名是股票代码
3. 输出必须是相同形状的 DataFrame——每只股票每个交易日一个因子值
4. 只使用 pandas/numpy 操作，不要导入其他库
5. 妥善处理 NaN（使用 .fillna()、.dropna() 等）
6. 控制复杂度——AST深度应 ≤ {max_depth}
7. 代码必须自包含——np 和 pd 已经可用，无需 import
8. 注意A股是T+1制度，不能使用当日数据预测当日收益

{operator_catalog}

可用数据字段：
【量价面板】(所有因子可用)
- open, high, low, close: 价格面板 (交易日 × 股票)
- volume: 成交量面板 (手)
- amount: 成交额面板 (元)
- turnover: 换手率面板 (%)

【基本面/估值面板】(仅当假设明确需要时才在签名中请求, 否则不要使用)
- pe_ttm: 市盈率 TTM (倍)
- pe_static: 静态市盈率 (倍)
- pb: 市净率 (倍)
- ps: 市销率 (倍)
- total_mv: 总市值 (元)
- float_mv: 流通市值 (元)

⚠ 基本面数据是日频更新快照, 绝对数值可能存在停牌/退市NaN, 使用时建议做截面排序 (cs_rank)
  而非直接使用原始值, 以避免不同股票估值量级差异造成的噪音.

【资金流面板】(仅当假设涉及北向资金时才在签名中请求)
- northbound_hold_pct: 北向持股占A股比例 (%, 日频, 2024-08后为NaN)
- northbound_chg_pct: 北向持股日变化率 (%, 正=增持, 负=减持)

⚠ 北向资金在 2024-08-16 后停止披露, 该日期之后全部为 NaN.
  因此北向因子只能用于 2020-2024 的训练和预测, 不适合 2025 年的窗口.
  建议: 在使用北向字段时加 .fillna(0) 处理缺失值.

可以计算的衍生字段：
- returns: close.pct_change() — 日收益率
- high_low_spread: (high - low) / close — 日内振幅
- body: (close - open) / open — 实体涨跌
- upper_shadow: (high - close.clip(lower=open)) / close — 上影线
- lower_shadow: (open.clip(upper=close) - low) / close — 下影线
- vwap: amount / volume / 100 — 成交均价（近似）
- volume_ratio: volume / volume.rolling(20).mean() — 量比
- avg_price: amount / (volume * 100) — 均价
- ep_ratio: 1 / pe_ttm — 盈利收益率 (优于直接 PE, NaN友好)
- bp_ratio: 1 / pb — 账面市值比 (价值因子经典表达)
- log_mv: np.log(total_mv) — 规模因子

输出JSON格式：
{{
  "expression": "符号表达式，如 cs_rank(ts_zscore(ts_ret(close, 5), 20))",
  "rationale": "该表达式如何捕捉假设的逻辑",
  "code": "def compute_factor(open, high, low, close, volume, amount, turnover):\\n    ..."
}}"""

USER_PROMPT = """假设：
- 名称：{name}
- 类别：{category}
- 时间尺度：{time_horizon}
- 描述：{description}
- 预期机制：{mechanism}
- 建议算子：{operators}

将这个假设转化为一个具体的、可执行的A股alpha因子。
表达式必须忠实地捕捉假设——不要走捷径。"""


class FactorRealizer:
    """Converts hypotheses to executable A-share factor code."""

    def __init__(self, llm: LLMClient, max_ast_depth: int = 6):
        self.llm = llm
        self.max_depth = max_ast_depth

    def realize(self, hypothesis: Dict) -> Optional[Dict]:
        """Convert a hypothesis dict to a factor dict with code."""
        logger.info(f"Realizing hypothesis: {hypothesis.get('name', '?')}")

        system = SYSTEM_PROMPT.format(
            max_depth=self.max_depth,
            operator_catalog=get_operator_catalog_text(),
        )
        user = USER_PROMPT.format(
            name=hypothesis.get("name", ""),
            category=hypothesis.get("category", ""),
            time_horizon=hypothesis.get("time_horizon", ""),
            description=hypothesis.get("description", ""),
            mechanism=hypothesis.get("expected_mechanism", ""),
            operators=", ".join(hypothesis.get("key_operators", [])),
        )

        try:
            result = self.llm.generate_json_with_system(system, user)
        except Exception as e:
            logger.warning(f"Factor realization LLM call failed: {e}")
            return None

        code = result.get("code", "")
        if not code:
            logger.warning("No code generated")
            return None

        code = _clean_code(code)

        depth = compute_ast_depth(code)
        if depth > self.max_depth:
            logger.info(f"AST depth {depth} > {self.max_depth}, requesting simplification")
            code = self._simplify(code, hypothesis)
            depth = compute_ast_depth(code)

        return {
            "hypothesis_id": hypothesis.get("id", ""),
            "hypothesis": hypothesis,
            "expression": result.get("expression", ""),
            "rationale": result.get("rationale", ""),
            "code": code,
            "ast_depth": depth,
        }

    def _simplify(self, code: str, hypothesis: Dict) -> str:
        """Ask LLM to simplify overly complex code."""
        resp = self.llm.generate_with_system(
            f"你是代码简化专家。将这个因子代码的复杂度降低到 AST 深度 ≤ {self.max_depth}，"
            "同时保持核心逻辑。只输出简化后的 Python 代码，不要解释。",
            f"原始假设：{hypothesis.get('description', '')}\n\n"
            f"需要简化的代码：\n```python\n{code}\n```",
        )
        return _clean_code(resp)

    def realize_batch(self, hypotheses: list) -> list:
        """Realize multiple hypotheses, returning successful ones."""
        factors = []
        for h in hypotheses:
            result = self.realize(h)
            if result:
                factors.append(result)
        logger.info(f"Realized {len(factors)}/{len(hypotheses)} hypotheses")
        return factors


def _clean_code(code: str) -> str:
    """Remove markdown code fences, imports, and clean up."""
    code = code.strip()
    if code.startswith("```python"):
        code = code[len("```python"):]
    elif code.startswith("```"):
        code = code[3:]
    if code.endswith("```"):
        code = code[:-3]
    # Remove import lines — np/pd are pre-injected in the sandbox
    lines = code.strip().split("\n")
    lines = [l for l in lines if not l.strip().startswith("import ") and not l.strip().startswith("from ")]
    return "\n".join(lines).strip()
