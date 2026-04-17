"""Factor evaluation metrics: IC, Rank IC, Sharpe, MDD, Calmar, etc.

Configured for A-share market: 252 trading days/year.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple


# Default for A-shares; overridden by config.data.ann_factor at runtime
_ANN_FACTOR = 252


def set_ann_factor(n: int):
    """Set the annualization factor (trading days per year)."""
    global _ANN_FACTOR
    _ANN_FACTOR = n


def information_coefficient(factor: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Daily IC (Pearson correlation between factor and forward returns)."""
    common_idx = factor.index.intersection(returns.index)
    common_cols = factor.columns.intersection(returns.columns)
    f = factor.loc[common_idx, common_cols]
    r = returns.loc[common_idx, common_cols]
    return f.corrwith(r, axis=1)


def rank_information_coefficient(factor: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Daily Rank IC (Spearman correlation)."""
    common_idx = factor.index.intersection(returns.index)
    common_cols = factor.columns.intersection(returns.columns)
    f = factor.loc[common_idx, common_cols].rank(axis=1)
    r = returns.loc[common_idx, common_cols].rank(axis=1)
    return f.corrwith(r, axis=1)


def long_short_returns(
    factor: pd.DataFrame, returns: pd.DataFrame, n_quantiles: int = 5
) -> pd.Series:
    """Long-short portfolio returns (top quantile - bottom quantile)."""
    common_idx = factor.index.intersection(returns.index)
    common_cols = factor.columns.intersection(returns.columns)
    f = factor.loc[common_idx, common_cols]
    r = returns.loc[common_idx, common_cols]

    ls_rets = []
    for date in common_idx:
        row_f = f.loc[date].dropna()
        row_r = r.loc[date].dropna()
        common = row_f.index.intersection(row_r.index)
        if len(common) < n_quantiles * 2:
            ls_rets.append(0.0)
            continue
        row_f = row_f[common]
        row_r = row_r[common]
        quantiles = pd.qcut(row_f, n_quantiles, labels=False, duplicates="drop")
        top = row_r[quantiles == quantiles.max()].mean()
        bottom = row_r[quantiles == quantiles.min()].mean()
        ls_rets.append(top - bottom)

    return pd.Series(ls_rets, index=common_idx)


def sharpe_ratio(returns: pd.Series, ann_factor: int = None) -> float:
    """Annualized Sharpe ratio."""
    af = ann_factor or _ANN_FACTOR
    if returns.std() == 0:
        return 0.0
    return returns.mean() / returns.std() * np.sqrt(af)


def max_drawdown(cum_returns: pd.Series) -> float:
    """Maximum drawdown from cumulative returns series."""
    peak = cum_returns.cummax()
    dd = (cum_returns - peak) / peak
    return dd.min()


def calmar_ratio(returns: pd.Series, ann_factor: int = None) -> float:
    """Calmar ratio = annualized return / |max drawdown|."""
    af = ann_factor or _ANN_FACTOR
    cum = (1 + returns).cumprod()
    if len(returns) == 0:
        return 0.0
    ann_ret = cum.iloc[-1] ** (af / len(returns)) - 1
    mdd = abs(max_drawdown(cum))
    if mdd == 0:
        return 0.0
    return ann_ret / mdd


def evaluate_factor(factor: pd.DataFrame, returns: pd.DataFrame) -> Dict[str, float]:
    """Comprehensive factor evaluation. Returns a dict of metrics."""
    ic = information_coefficient(factor, returns)
    rank_ic = rank_information_coefficient(factor, returns)
    ls = long_short_returns(factor, returns)

    cum_ls = (1 + ls).cumprod()

    metrics = {
        "ic_mean": ic.mean(),
        "ic_std": ic.std(),
        "ic_ir": ic.mean() / ic.std() if ic.std() > 0 else 0,
        "rank_ic_mean": rank_ic.mean(),
        "rank_ic_std": rank_ic.std(),
        "sharpe": sharpe_ratio(ls),
        "annual_return": cum_ls.iloc[-1] ** (_ANN_FACTOR / len(ls)) - 1 if len(ls) > 0 else 0,
        "max_drawdown": max_drawdown(cum_ls),
        "calmar": calmar_ratio(ls),
        "turnover": _factor_turnover(factor),
    }
    return metrics


def _factor_turnover(factor: pd.DataFrame) -> float:
    """Average daily rank turnover of factor values."""
    ranks = factor.rank(axis=1, pct=True)
    daily_change = ranks.diff().abs().mean(axis=1)
    return daily_change.mean()


def compute_step_rewards(metrics: Dict[str, float]) -> Dict[str, float]:
    """Step-level rewards for trajectory evolution.

    Uses CV metrics to prevent overfitting. Penalizes high IC variance across folds.
    """
    ic = metrics.get("ic_mean", 0)
    rank_ic = metrics.get("rank_ic_mean", 0)
    sharpe = metrics.get("sharpe", 0)
    calmar = metrics.get("calmar", 0)
    # CV stability penalty: high std across folds = unstable = likely overfit
    ic_cv_std = metrics.get("ic_cv_std", 0)
    ic_cv_min = metrics.get("ic_cv_min", 0)
    stability_bonus = max(0, ic_cv_min) * 50  # Reward if IC positive in worst fold

    base = (
        0.3 * ic * 100
        + 0.3 * rank_ic * 100
        + 0.2 * sharpe
        + 0.2 * calmar
    )
    # Penalize unstable factors, reward stable ones
    penalty = ic_cv_std * 50
    overall = base - penalty + stability_bonus

    return {
        "hypothesis": ic * 100,
        "expression": rank_ic * 100,
        "code": sharpe,
        "overall": overall,
    }


def compute_ic_halflife(ic_series: pd.Series) -> float:
    """Estimate IC half-life via autocorrelation decay.

    Fits exponential decay to the IC autocorrelation function.
    Returns half-life in trading days. Higher = more persistent factor.
    """
    if len(ic_series) < 60:
        return 0.0

    ic_clean = ic_series.dropna()
    if len(ic_clean) < 60:
        return 0.0

    # Compute autocorrelation at lags 1..20
    max_lag = min(20, len(ic_clean) // 3)
    autocorrs = []
    for lag in range(1, max_lag + 1):
        ac = ic_clean.autocorr(lag)
        if np.isnan(ac):
            ac = 0.0
        autocorrs.append(ac)

    autocorrs = np.array(autocorrs)

    # Find where autocorrelation drops below 0.5 (half-life definition)
    above_half = np.where(autocorrs >= 0.5)[0]
    if len(above_half) == 0:
        return 1.0  # Decays within 1 day

    halflife = above_half[-1] + 2  # +2 because lag starts at 1 and we want days

    return float(halflife)


def filter_by_halflife(
    factor_values: Dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    min_halflife: int = 5,
) -> Dict[str, pd.DataFrame]:
    """Filter factors by IC half-life. Keep only persistent factors.

    Args:
        factor_values: {factor_id: factor_panel}
        returns: forward returns panel
        min_halflife: minimum IC autocorrelation half-life in days

    Returns:
        Filtered dict with only persistent factors.
    """
    kept = {}
    for fid, fv in factor_values.items():
        common = fv.index.intersection(returns.index)
        if len(common) < 60:
            continue
        ic = information_coefficient(fv.loc[common], returns.loc[common])
        hl = compute_ic_halflife(ic)
        if hl >= min_halflife:
            kept[fid] = fv

    return kept
