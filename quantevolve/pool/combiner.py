"""
Factor Combination Optimizer

The paper's IC=0.1501 comes from a WEIGHTED COMBINATION of the entire factor pool,
not a single factor. This module implements:
  1. IC-weighted combination (simple but effective)
  2. Greedy forward selection with IC-IR maximization
  3. Ridge-regularized combination to prevent overfitting
  4. OOS evaluation of the composite alpha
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


class FactorCombiner:
    """Combines multiple alpha factors into a composite signal."""

    def __init__(self, returns: pd.DataFrame, train_end: pd.Timestamp):
        self.returns = returns
        self.train_end = train_end
        self._train_ret = returns.loc[:train_end]
        self._test_ret = returns.loc[train_end:]

    def ic_weighted_combine(
        self,
        factor_values: Dict[str, pd.DataFrame],
        use_rank_ic: bool = False,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """IC-weighted factor combination.

        Each factor is weighted by its train-period IC magnitude.
        The composite factor = sum(w_i * rank(factor_i)).
        """
        if not factor_values:
            return pd.DataFrame(), {}

        # Compute IC weights from train period
        weights = {}
        for fid, fv in factor_values.items():
            fv_train = fv.loc[:self.train_end]
            ret_train = self._train_ret
            common = fv_train.index.intersection(ret_train.index)
            if len(common) < 60:
                continue

            if use_rank_ic:
                ic = rank_information_coefficient(fv_train.loc[common], ret_train.loc[common])
            else:
                ic = information_coefficient(fv_train.loc[common], ret_train.loc[common])

            ic_mean = ic.mean()
            if abs(ic_mean) > 0.001:  # Only include factors with meaningful IC
                weights[fid] = ic_mean

        if not weights:
            logger.warning("No factors with meaningful IC for combination")
            return pd.DataFrame(), {}

        # Normalize weights (allow negative = short underperforming factors)
        total = sum(abs(v) for v in weights.values())
        weights = {k: v / total for k, v in weights.items()}

        logger.info(f"IC-weighted combination: {len(weights)} factors")
        for fid, w in sorted(weights.items(), key=lambda x: -abs(x[1]))[:10]:
            logger.info(f"  {fid}: w={w:+.3f}")

        # Combine: cross-sectional rank each factor, then weighted sum
        composite = None
        for fid, w in weights.items():
            ranked = factor_values[fid].rank(axis=1, pct=True)
            if composite is None:
                composite = ranked * w
            else:
                # Align indices
                common_idx = composite.index.intersection(ranked.index)
                common_cols = composite.columns.intersection(ranked.columns)
                composite = composite.loc[common_idx, common_cols]
                composite = composite + ranked.loc[common_idx, common_cols] * w

        return composite, weights

    def greedy_forward_select(
        self,
        factor_values: Dict[str, pd.DataFrame],
        max_factors: int = 30,
        min_marginal_ic: float = 0.001,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Greedy forward selection: add factors one at a time to maximize IC-IR.

        At each step, pick the factor whose addition most improves the
        composite IC-IR on the train set. Stop when marginal improvement < threshold.
        """
        if not factor_values:
            return pd.DataFrame(), []

        ret_train = self._train_ret
        selected = []
        remaining = list(factor_values.keys())
        current_composite = None
        best_ic_ir = -np.inf

        for step in range(min(max_factors, len(remaining))):
            best_candidate = None
            best_candidate_icir = -np.inf

            for fid in remaining:
                # Trial: add this factor to current composite
                ranked = factor_values[fid].rank(axis=1, pct=True)
                if current_composite is None:
                    trial = ranked
                else:
                    common_idx = current_composite.index.intersection(ranked.index)
                    common_cols = current_composite.columns.intersection(ranked.columns)
                    # Equal weight for simplicity in greedy search
                    n = len(selected) + 1
                    trial = (current_composite.loc[common_idx, common_cols] * len(selected) + ranked.loc[common_idx, common_cols]) / n

                # Evaluate trial composite on train
                common = trial.index.intersection(ret_train.index)
                if len(common) < 60:
                    continue
                trial_c = trial.loc[common]
                ret_c = ret_train.loc[common]
                common_cols = trial_c.columns.intersection(ret_c.columns)
                trial_c = trial_c[common_cols]
                ret_c = ret_c[common_cols]

                ic = information_coefficient(trial_c, ret_c)
                ic_ir = ic.mean() / ic.std() if ic.std() > 0 else 0

                if ic_ir > best_candidate_icir:
                    best_candidate_icir = ic_ir
                    best_candidate = fid

            if best_candidate is None:
                break

            # Check marginal improvement
            marginal = best_candidate_icir - best_ic_ir
            if step > 0 and marginal < min_marginal_ic:
                logger.info(f"  Step {step}: marginal IC-IR improvement {marginal:.4f} < {min_marginal_ic}, stopping")
                break

            # Accept this factor
            selected.append(best_candidate)
            remaining.remove(best_candidate)
            best_ic_ir = best_candidate_icir

            ranked = factor_values[best_candidate].rank(axis=1, pct=True)
            if current_composite is None:
                current_composite = ranked
            else:
                common_idx = current_composite.index.intersection(ranked.index)
                common_cols = current_composite.columns.intersection(ranked.columns)
                n = len(selected)
                current_composite = (current_composite.loc[common_idx, common_cols] * (n - 1) + ranked.loc[common_idx, common_cols]) / n

            logger.info(f"  Step {step+1}: +{best_candidate}, IC-IR={best_ic_ir:.4f}, total={len(selected)}")

        logger.info(f"Greedy selection: {len(selected)} factors, IC-IR={best_ic_ir:.4f}")
        return current_composite, selected

    def ridge_combine(
        self,
        factor_values: Dict[str, pd.DataFrame],
        alpha: float = 1.0,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Ridge-regularized factor combination.

        Solve: min_w ||r - F @ w||^2 + alpha * ||w||^2
        where F is the (T x K) matrix of cross-sectional ranked factor averages,
        and r is the cross-sectional average return.
        """
        if len(factor_values) < 2:
            return self.ic_weighted_combine(factor_values)

        ret_train = self._train_ret

        # Build factor matrix: each column = daily cross-sectional mean of ranked factor
        factor_ids = list(factor_values.keys())
        daily_signals = {}
        for fid in factor_ids:
            fv = factor_values[fid].loc[:self.train_end]
            ranked = fv.rank(axis=1, pct=True)
            daily_signals[fid] = ranked.mean(axis=1)  # Daily average rank

        F = pd.DataFrame(daily_signals).dropna()
        # Daily cross-sectional mean return
        r = ret_train.mean(axis=1)
        common = F.index.intersection(r.index)
        F = F.loc[common]
        r = r.loc[common]

        if len(common) < 60:
            return self.ic_weighted_combine(factor_values)

        # Ridge regression
        F_np = F.values
        r_np = r.values
        I = np.eye(F_np.shape[1])
        w = np.linalg.solve(F_np.T @ F_np + alpha * I, F_np.T @ r_np)

        weights = {fid: float(w[i]) for i, fid in enumerate(factor_ids)}

        # Normalize
        total = sum(abs(v) for v in weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}

        # Build composite
        composite = None
        for fid, wt in weights.items():
            if abs(wt) < 0.01:  # Skip negligible weights
                continue
            ranked = factor_values[fid].rank(axis=1, pct=True)
            if composite is None:
                composite = ranked * wt
            else:
                common_idx = composite.index.intersection(ranked.index)
                common_cols = composite.columns.intersection(ranked.columns)
                composite = composite.loc[common_idx, common_cols] + ranked.loc[common_idx, common_cols] * wt

        n_active = sum(1 for v in weights.values() if abs(v) >= 0.01)
        logger.info(f"Ridge combination: {n_active} active factors (alpha={alpha})")
        return composite, weights

    def evaluate_composite(self, composite: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Evaluate composite factor on train, test, and full period."""
        result = {}
        for period_name, ret in [("train", self._train_ret), ("test", self._test_ret), ("full", self.returns)]:
            common = composite.index.intersection(ret.index)
            if len(common) < 30:
                result[period_name] = {}
                continue
            result[period_name] = evaluate_factor(composite.loc[common], ret.loc[common])

            ic = information_coefficient(composite.loc[common], ret.loc[common])
            result[period_name]["ic_ir"] = ic.mean() / ic.std() if ic.std() > 0 else 0

        return result
