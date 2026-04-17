"""
Adaptive Factor Combination with Dynamic Weight Rebalancing

Solves the 2025 OOS failure: static weights trained on 2020-2024 cannot adapt
to market regime changes. This module implements:

  1. Expanding-window monthly rebalancing: weights update every month using
     all data up to that point (no future leakage)
  2. Decay-weighted IC: recent IC matters more than historical IC
  3. Category-balanced allocation: no single factor category dominates
  4. Automatic factor deactivation: factors with trailing IC < 0 get zeroed out

The composite signal at time t uses only information available at time t.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from loguru import logger

from quantevolve.evaluation.metrics import (
    information_coefficient, rank_information_coefficient,
    long_short_returns, sharpe_ratio, max_drawdown, calmar_ratio,
    evaluate_factor,
)


class AdaptiveCombiner:
    """Monthly-rebalanced factor combination with regime adaptation."""

    def __init__(
        self,
        returns: pd.DataFrame,
        lookback_days: int = 120,      # IC estimation window (trading days)
        halflife_days: int = 40,       # Exponential decay half-life for IC weighting
        rebalance_freq: str = "M",     # M=monthly, Q=quarterly
        max_per_category: int = 5,     # Max factors per category in combination
        min_trailing_ic: float = -0.005,  # Deactivate factors below this
        max_total_factors: int = 15,   # Max factors in combination
    ):
        self.returns = returns
        self.lookback = lookback_days
        self.halflife = halflife_days
        self.rebalance_freq = rebalance_freq
        self.max_per_category = max_per_category
        self.min_trailing_ic = min_trailing_ic
        self.max_total_factors = max_total_factors

    def combine_adaptive(
        self,
        factor_values: Dict[str, pd.DataFrame],
        factor_categories: Dict[str, str],
        start_date: Optional[pd.Timestamp] = None,
        end_date: Optional[pd.Timestamp] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Build adaptive composite factor with monthly rebalancing.

        Args:
            factor_values: {factor_id: factor_panel (dates × stocks)}
            factor_categories: {factor_id: category_name}
            start_date: first date to produce signals (needs lookback before this)
            end_date: last date

        Returns:
            composite: DataFrame (dates × stocks) of composite factor values
            weight_history: DataFrame (rebalance_dates × factor_ids) of weight snapshots
        """
        # Get common date range
        all_dates = self.returns.index.sort_values()
        if start_date:
            all_dates = all_dates[all_dates >= start_date]
        if end_date:
            all_dates = all_dates[all_dates <= end_date]

        # Determine rebalance dates (month-ends)
        rebal_dates = pd.Series(all_dates).groupby(
            [all_dates.year, all_dates.month]
        ).last().values
        rebal_dates = pd.DatetimeIndex(rebal_dates).sort_values()

        logger.info(f"Adaptive combination: {len(factor_values)} factors, "
                    f"{len(rebal_dates)} rebalance points, "
                    f"lookback={self.lookback}d, halflife={self.halflife}d")

        # Pre-rank all factors (once)
        ranked_factors = {}
        for fid, fv in factor_values.items():
            ranked_factors[fid] = fv.rank(axis=1, pct=True)

        # Build composite day by day, rebalancing weights at each rebal_date
        composite_rows = {}
        weight_history = {}
        current_weights = {}

        for i, date in enumerate(all_dates):
            # Check if we need to rebalance
            if date in rebal_dates or not current_weights:
                current_weights = self._compute_weights(
                    factor_values, factor_categories, date
                )
                weight_history[date] = dict(current_weights)

                n_active = sum(1 for w in current_weights.values() if abs(w) > 0.001)
                if n_active > 0:
                    logger.debug(f"  Rebalance {date.date()}: {n_active} active factors")

            # Apply current weights to produce composite signal
            if not current_weights:
                continue

            row = None
            for fid, w in current_weights.items():
                if abs(w) < 0.001:
                    continue
                if fid not in ranked_factors:
                    continue
                rf = ranked_factors[fid]
                if date not in rf.index:
                    continue

                factor_row = rf.loc[date]
                if row is None:
                    row = factor_row * w
                else:
                    common_cols = row.index.intersection(factor_row.index)
                    row = row[common_cols] + factor_row[common_cols] * w

            if row is not None:
                composite_rows[date] = row

        if not composite_rows:
            logger.warning("No composite rows produced")
            return pd.DataFrame(), pd.DataFrame()

        composite = pd.DataFrame(composite_rows).T
        composite.index.name = "date"

        wh = pd.DataFrame(weight_history).T
        wh.index.name = "date"

        logger.info(f"Composite: {composite.shape[0]} days, "
                    f"rebalanced {len(weight_history)} times")

        return composite, wh

    def _compute_weights(
        self,
        factor_values: Dict[str, pd.DataFrame],
        factor_categories: Dict[str, str],
        as_of_date: pd.Timestamp,
    ) -> Dict[str, float]:
        """Compute factor weights using only data up to as_of_date.

        Steps:
          1. Compute decay-weighted IC for each factor over lookback window
          2. Filter: drop factors with trailing IC < min_trailing_ic
          3. Category balance: cap each category at max_per_category
          4. Select top max_total_factors by IC
          5. Normalize weights
        """
        # Lookback window
        window_start = as_of_date - pd.Timedelta(days=int(self.lookback * 1.5))  # ~1.5x for calendar days
        ret_window = self.returns.loc[
            (self.returns.index >= window_start) & (self.returns.index <= as_of_date)
        ]

        if len(ret_window) < 30:
            return {}

        # Step 1: Compute decay-weighted IC for each factor
        factor_scores = {}
        for fid, fv in factor_values.items():
            fv_window = fv.loc[
                (fv.index >= window_start) & (fv.index <= as_of_date)
            ]
            common = fv_window.index.intersection(ret_window.index)
            if len(common) < 30:
                continue

            ic_series = information_coefficient(
                fv_window.loc[common], ret_window.loc[common]
            )

            # Exponential decay weighting: recent IC matters more
            n = len(ic_series)
            decay = np.exp(-np.log(2) / self.halflife * np.arange(n)[::-1])
            decay /= decay.sum()
            weighted_ic = (ic_series.values * decay).sum()

            # Also compute simple trailing IC for deactivation check
            trailing_ic = ic_series.tail(20).mean() if len(ic_series) >= 20 else ic_series.mean()

            factor_scores[fid] = {
                "weighted_ic": weighted_ic,
                "trailing_ic": trailing_ic,
                "category": factor_categories.get(fid, "unknown"),
            }

        if not factor_scores:
            return {}

        # Step 2: Filter by trailing IC
        active = {
            fid: info for fid, info in factor_scores.items()
            if info["trailing_ic"] >= self.min_trailing_ic
        }

        if not active:
            # Relax: take top half by weighted_ic
            sorted_all = sorted(factor_scores.items(), key=lambda x: -x[1]["weighted_ic"])
            active = dict(sorted_all[:max(3, len(sorted_all) // 2)])

        # Step 3: Category balance
        by_category = {}
        for fid, info in active.items():
            cat = info["category"]
            by_category.setdefault(cat, []).append((fid, info["weighted_ic"]))

        balanced = {}
        for cat, items in by_category.items():
            # Sort by weighted IC within category, take top N
            items.sort(key=lambda x: -x[1])
            for fid, wic in items[:self.max_per_category]:
                balanced[fid] = wic

        if not balanced:
            return {}

        # Step 4: Global top-N selection
        sorted_balanced = sorted(balanced.items(), key=lambda x: -abs(x[1]))
        selected = dict(sorted_balanced[:self.max_total_factors])

        # Step 5: Normalize weights
        # Only use positive-IC factors for long weights
        pos = {k: v for k, v in selected.items() if v > 0}
        if not pos:
            return {}

        total = sum(v for v in pos.values())
        weights = {k: v / total for k, v in pos.items()}

        return weights

    def evaluate(
        self,
        composite: pd.DataFrame,
        period_start: Optional[pd.Timestamp] = None,
        period_end: Optional[pd.Timestamp] = None,
    ) -> Dict[str, float]:
        """Evaluate composite factor on a specific period."""
        ret = self.returns
        if period_start:
            ret = ret.loc[ret.index >= period_start]
            composite = composite.loc[composite.index >= period_start]
        if period_end:
            ret = ret.loc[ret.index <= period_end]
            composite = composite.loc[composite.index <= period_end]

        common = composite.index.intersection(ret.index)
        if len(common) < 20:
            return {}

        comp = composite.loc[common]
        r = ret.loc[common]

        ic = information_coefficient(comp, r)
        rank_ic = rank_information_coefficient(comp, r)
        ls = long_short_returns(comp, r)
        cum = (1 + ls).cumprod()

        return {
            "ic_mean": ic.mean(),
            "ic_std": ic.std(),
            "ic_ir": ic.mean() / ic.std() if ic.std() > 0 else 0,
            "rank_ic_mean": rank_ic.mean(),
            "sharpe": sharpe_ratio(ls),
            "annual_return": cum.iloc[-1] ** (252 / len(ls)) - 1 if len(ls) > 0 else 0,
            "max_drawdown": max_drawdown(cum),
            "calmar": calmar_ratio(ls),
            "total_return": cum.iloc[-1] - 1 if len(cum) > 0 else 0,
            "n_days": len(common),
            "ic_series": ic,
            "ls_returns": ls,
            "cum_ls": cum,
        }
