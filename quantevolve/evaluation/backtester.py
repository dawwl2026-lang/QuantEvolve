"""Factor backtesting engine with Purged K-Fold Cross-Validation.

Key anti-overfitting design:
  - Purged K-Fold: training folds have a gap (purge window) before test fold
    to prevent look-ahead leakage from rolling features
  - Factor selection uses CV-mean IC, not single train IC
  - Final OOS holdout is never touched during evolution

V4: Supports extended fundamental panels (pe_ttm, pb, ps, total_mv, float_mv)
    via adaptive argument passing — existing 7-arg factors remain compatible.
"""

import inspect
import traceback
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from quantevolve.data.data_manager import DataManager
from quantevolve.evaluation.metrics import evaluate_factor

# Standard factor signature (V3 compatible)
_STD_FIELDS = ["open", "high", "low", "close", "volume", "amount", "turnover"]


class Backtester:
    """Executes factor code and evaluates with purged k-fold CV."""

    def __init__(self, data_manager: DataManager, n_folds: int = 5, purge_days: int = 20):
        self.dm = data_manager

        # Core price/volume panels
        self._panels = {f: data_manager.get_panel(f) for f in _STD_FIELDS}

        # Extended fundamental panels (V4) — only load if enabled
        self._ext_fields: List[str] = []
        if getattr(data_manager.config, "enable_extended_fields", False):
            for f in data_manager.config.extended_fields:
                panel = data_manager.get_extended_panel(f)
                if not panel.empty:
                    # Align to price panel's column universe
                    common = self._panels["close"].columns.intersection(panel.columns)
                    panel = panel[common].reindex(columns=self._panels["close"].columns)
                    self._panels[f] = panel
                    self._ext_fields.append(f)
                    logger.info(f"Loaded extended panel: {f} ({len(common)} stocks)")
                else:
                    logger.warning(f"Extended panel '{f}' is empty, skipped")

        # Flow panels (V4.1): 北向资金
        if getattr(data_manager.config, "enable_flow_fields", False):
            nb_panel = data_manager.get_northbound_panel("hold_pct")
            if not nb_panel.empty:
                common = self._panels["close"].columns.intersection(nb_panel.columns)
                self._panels["northbound_hold_pct"] = nb_panel[common].reindex(
                    columns=self._panels["close"].columns)
                self._ext_fields.append("northbound_hold_pct")
                logger.info(f"Loaded northbound panel: hold_pct ({len(common)} stocks)")

                # Also provide change rate
                if hasattr(data_manager, "_nb_chg_panel"):
                    chg = data_manager._nb_chg_panel
                    self._panels["northbound_chg_pct"] = chg[common].reindex(
                        columns=self._panels["close"].columns)
                    self._ext_fields.append("northbound_chg_pct")
                    logger.info(f"Loaded northbound panel: chg_pct")

        self._returns = data_manager.get_returns(period=1)
        self._train_end = data_manager.train_test_split()
        self._n_folds = n_folds
        self._purge_days = purge_days

        # Pre-compute CV fold indices (only on train period)
        train_idx = self._returns.loc[:self._train_end].index
        self._cv_folds = self._build_purged_folds(train_idx, n_folds, purge_days)

    @staticmethod
    def _build_purged_folds(idx: pd.DatetimeIndex, n_folds: int, purge: int) -> List[dict]:
        """Build purged k-fold split indices."""
        n = len(idx)
        fold_size = n // n_folds
        folds = []
        for i in range(n_folds):
            test_start = i * fold_size
            test_end = min((i + 1) * fold_size, n)
            test_idx = idx[test_start:test_end]

            # Purge: exclude `purge` days before test start from train
            purge_start = max(0, test_start - purge)
            train_mask = np.ones(n, dtype=bool)
            train_mask[purge_start:test_end] = False
            train_idx_fold = idx[train_mask]

            folds.append({"train": train_idx_fold, "test": test_idx})
        return folds

    def execute_factor(self, code: str) -> Optional[pd.DataFrame]:
        """Execute factor code and return the factor values panel.

        Adaptive arg passing (V4):
          - Inspects compute_factor signature
          - Passes only the args the function declares
          - Supports both legacy 7-arg signature and extended signatures
            with pe_ttm/pb/ps/total_mv/float_mv
        """
        local_vars = {name: panel.copy() for name, panel in self._panels.items()}
        local_vars["np"] = np
        local_vars["pd"] = pd

        try:
            global_vars = {
                "__builtins__": {
                    "range": range, "len": len, "sum": sum, "abs": abs,
                    "min": min, "max": max, "float": float, "int": int,
                    "True": True, "False": False, "None": None,
                    "print": lambda *a, **k: None,
                },
                "np": np,
                "pd": pd,
            }
            exec(code, global_vars, local_vars)

            if "compute_factor" in local_vars:
                fn = local_vars["compute_factor"]
                # Adaptive arg passing based on function signature
                try:
                    sig = inspect.signature(fn)
                    param_names = list(sig.parameters.keys())
                except (TypeError, ValueError):
                    param_names = _STD_FIELDS

                kwargs = {}
                for name in param_names:
                    if name in self._panels:
                        kwargs[name] = self._panels[name]
                    else:
                        # Unknown parameter — skip (function will use its default)
                        logger.debug(f"Factor requests unknown panel: {name}")

                factor = fn(**kwargs)
            elif "factor" in local_vars:
                factor = local_vars["factor"]
            else:
                return None

            if not isinstance(factor, pd.DataFrame):
                factor = pd.DataFrame(factor)

            if factor.isna().all().all():
                return None
            if factor.std().sum() == 0:
                return None

            return factor

        except Exception as e:
            logger.debug(f"Factor execution failed: {e}")
            return None

    def evaluate_cv(self, code: str) -> Optional[Dict[str, float]]:
        """Evaluate factor using purged k-fold CV. Returns mean metrics across folds.

        This is the PRIMARY evaluation used during evolution to prevent overfitting.
        """
        factor = self.execute_factor(code)
        if factor is None:
            return None

        fold_metrics = []
        for fold in self._cv_folds:
            test_idx = fold["test"]
            common = factor.index.intersection(test_idx).intersection(self._returns.index)
            if len(common) < 20:
                continue

            fv = factor.loc[common]
            ret = self._returns.loc[common]
            try:
                m = evaluate_factor(fv, ret)
                fold_metrics.append(m)
            except Exception:
                continue

        if len(fold_metrics) < 2:
            return None

        # Average across folds
        avg = {}
        for key in fold_metrics[0]:
            vals = [fm[key] for fm in fold_metrics if key in fm]
            avg[key] = np.mean(vals)

        # Also track IC stability across folds (low std = more robust)
        ic_vals = [fm["ic_mean"] for fm in fold_metrics]
        avg["ic_cv_std"] = np.std(ic_vals)
        avg["ic_cv_min"] = np.min(ic_vals)

        return avg

    def evaluate(self, code: str, period: str = "train") -> Optional[Dict[str, float]]:
        """Evaluate on a specific period (for reporting, not for evolution selection)."""
        factor = self.execute_factor(code)
        if factor is None:
            return None

        if period == "train":
            factor = factor.loc[:self._train_end]
            returns = self._returns.loc[:self._train_end]
        elif period == "test":
            factor = factor.loc[self._train_end:]
            returns = self._returns.loc[self._train_end:]
        else:
            returns = self._returns

        common_idx = factor.index.intersection(returns.index)
        if len(common_idx) < 30:
            return None

        return evaluate_factor(factor.loc[common_idx], returns.loc[common_idx])

    def full_evaluate(self, code: str) -> Optional[Dict[str, Dict[str, float]]]:
        """CV evaluation (for evolution) + train/test (for reporting)."""
        cv_metrics = self.evaluate_cv(code)
        if cv_metrics is None:
            return None

        train_metrics = self.evaluate(code, "train")
        test_metrics = self.evaluate(code, "test")

        return {
            "cv": cv_metrics,          # Used for evolution selection
            "train": train_metrics or {},
            "test": test_metrics or {},
        }
