"""
Operator Library & AST for factor expressions.

Provides structured operators for building alpha factors from OHLCV data.
The AST representation enables:
  - Complexity control (depth limits)
  - Similarity measurement (subtree comparison)
  - Semantic consistency between hypothesis and code
"""

import ast
import hashlib
import textwrap
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


class OpCategory(Enum):
    TRANSFORM = "transform"      # Single-series transforms
    CROSS_SECTION = "cross_section"  # Cross-sectional ops
    TIME_SERIES = "time_series"  # Rolling window ops
    ARITHMETIC = "arithmetic"    # Basic math
    LOGICAL = "logical"          # Comparison / filtering


@dataclass
class Operator:
    name: str
    category: OpCategory
    description: str
    signature: str  # e.g. "ts_mean(x, window)"
    numpy_impl: str  # Implementation hint for code generation


# ─── Operator Registry ───────────────────────────────────────────────

OPERATORS: Dict[str, Operator] = {}


def _register(name, cat, desc, sig, impl):
    OPERATORS[name] = Operator(name, cat, desc, sig, impl)


# Time-series operators
_register("ts_mean", OpCategory.TIME_SERIES,
          "Rolling mean over window",
          "ts_mean(x, window)",
          "x.rolling(window).mean()")

_register("ts_std", OpCategory.TIME_SERIES,
          "Rolling standard deviation",
          "ts_std(x, window)",
          "x.rolling(window).std()")

_register("ts_max", OpCategory.TIME_SERIES,
          "Rolling maximum",
          "ts_max(x, window)",
          "x.rolling(window).max()")

_register("ts_min", OpCategory.TIME_SERIES,
          "Rolling minimum",
          "ts_min(x, window)",
          "x.rolling(window).min()")

_register("ts_rank", OpCategory.TIME_SERIES,
          "Rolling rank (percentile)",
          "ts_rank(x, window)",
          "x.rolling(window).apply(lambda s: s.rank().iloc[-1] / len(s), raw=False)")

_register("ts_corr", OpCategory.TIME_SERIES,
          "Rolling correlation between two series",
          "ts_corr(x, y, window)",
          "x.rolling(window).corr(y)")

_register("ts_cov", OpCategory.TIME_SERIES,
          "Rolling covariance",
          "ts_cov(x, y, window)",
          "x.rolling(window).cov(y)")

_register("ts_delta", OpCategory.TIME_SERIES,
          "Difference over period",
          "ts_delta(x, period)",
          "x.diff(period)")

_register("ts_delay", OpCategory.TIME_SERIES,
          "Lag value by period",
          "ts_delay(x, period)",
          "x.shift(period)")

_register("ts_ret", OpCategory.TIME_SERIES,
          "Return over period",
          "ts_ret(x, period)",
          "x.pct_change(period)")

_register("ts_sum", OpCategory.TIME_SERIES,
          "Rolling sum",
          "ts_sum(x, window)",
          "x.rolling(window).sum()")

_register("ts_skew", OpCategory.TIME_SERIES,
          "Rolling skewness",
          "ts_skew(x, window)",
          "x.rolling(window).skew()")

_register("ts_kurt", OpCategory.TIME_SERIES,
          "Rolling kurtosis",
          "ts_kurt(x, window)",
          "x.rolling(window).kurt()")

_register("ts_zscore", OpCategory.TIME_SERIES,
          "Rolling z-score",
          "ts_zscore(x, window)",
          "(x - x.rolling(window).mean()) / x.rolling(window).std()")

_register("ts_ema", OpCategory.TIME_SERIES,
          "Exponential moving average",
          "ts_ema(x, span)",
          "x.ewm(span=span, adjust=False).mean()")

_register("ts_decay_linear", OpCategory.TIME_SERIES,
          "Linearly-weighted moving average",
          "ts_decay_linear(x, window)",
          "x.rolling(window).apply(lambda s: (s * range(1, len(s)+1)).sum() / sum(range(1, len(s)+1)), raw=True)")

# Cross-sectional operators
_register("cs_rank", OpCategory.CROSS_SECTION,
          "Cross-sectional rank (percentile across assets at each time)",
          "cs_rank(x)",
          "x.rank(axis=1, pct=True)")

_register("cs_zscore", OpCategory.CROSS_SECTION,
          "Cross-sectional z-score",
          "cs_zscore(x)",
          "(x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)")

_register("cs_demean", OpCategory.CROSS_SECTION,
          "Cross-sectional demeaning",
          "cs_demean(x)",
          "x.sub(x.mean(axis=1), axis=0)")

# Transform operators
_register("log", OpCategory.TRANSFORM, "Natural logarithm", "log(x)",
          "np.log(x)")
_register("abs", OpCategory.TRANSFORM, "Absolute value", "abs(x)",
          "np.abs(x)")
_register("sign", OpCategory.TRANSFORM, "Sign function", "sign(x)",
          "np.sign(x)")
_register("power", OpCategory.TRANSFORM, "Power", "power(x, n)",
          "np.power(x, n)")
_register("clip", OpCategory.TRANSFORM, "Clip to range", "clip(x, lo, hi)",
          "x.clip(lo, hi)")

# Arithmetic operators
_register("add", OpCategory.ARITHMETIC, "Addition", "add(x, y)", "x + y")
_register("sub", OpCategory.ARITHMETIC, "Subtraction", "sub(x, y)", "x - y")
_register("mul", OpCategory.ARITHMETIC, "Multiplication", "mul(x, y)", "x * y")
_register("div", OpCategory.ARITHMETIC, "Safe division", "div(x, y)",
          "x / y.replace(0, np.nan)")

# Logical / conditional
_register("if_else", OpCategory.LOGICAL, "Conditional", "if_else(cond, x, y)",
          "np.where(cond, x, y)")
_register("gt", OpCategory.LOGICAL, "Greater than", "gt(x, y)", "(x > y).astype(float)")
_register("lt", OpCategory.LOGICAL, "Less than", "lt(x, y)", "(x < y).astype(float)")


def get_operator_catalog_text() -> str:
    """Generate a text description of all operators for LLM prompts."""
    lines = ["Available operators for factor construction:\n"]
    by_cat: Dict[str, List[Operator]] = {}
    for op in OPERATORS.values():
        by_cat.setdefault(op.category.value, []).append(op)

    for cat, ops in sorted(by_cat.items()):
        lines.append(f"\n## {cat.upper()}")
        for op in ops:
            lines.append(f"  - {op.signature}: {op.description}")
    return "\n".join(lines)


# ─── AST Utilities ───────────────────────────────────────────────────

def compute_ast_depth(code: str) -> int:
    """Compute the maximum AST depth of a Python code string."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return -1

    def _depth(node):
        children = list(ast.iter_child_nodes(node))
        if not children:
            return 1
        return 1 + max(_depth(c) for c in children)

    return _depth(tree)


def compute_ast_hash(code: str) -> str:
    """Hash the normalized AST structure for dedup."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return hashlib.md5(code.encode()).hexdigest()
    return hashlib.md5(ast.dump(tree).encode()).hexdigest()


def ast_similarity(code_a: str, code_b: str) -> float:
    """Compute structural similarity between two factor codes using AST subtree overlap.

    Returns value in [0, 1] where 1 means identical structure.
    """
    try:
        tree_a = ast.parse(code_a)
        tree_b = ast.parse(code_b)
    except SyntaxError:
        return 0.0

    def _subtrees(tree) -> Set[str]:
        subs = set()
        for node in ast.walk(tree):
            subs.add(ast.dump(node))
        return subs

    subs_a = _subtrees(tree_a)
    subs_b = _subtrees(tree_b)

    if not subs_a and not subs_b:
        return 1.0
    intersection = subs_a & subs_b
    union = subs_a | subs_b
    return len(intersection) / len(union) if union else 0.0
