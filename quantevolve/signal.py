"""
实盘信号生成模块

读取 WalkForward 导出的因子库, 获取最新 A 股数据, 计算因子值,
IC 加权组合 → 输出持仓权重.

用法:
    from quantevolve.signal import SignalGenerator
    sg = SignalGenerator("output_wf_v4/factor_library.json", index_code="000300")
    weights = sg.generate()    # 返回 {stock_code: weight} 字典
    sg.print_report(weights)   # 打印调仓建议
"""

import inspect
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger


class SignalGenerator:
    """Generate daily portfolio weights from a Walk-Forward factor library."""

    def __init__(
        self,
        factor_library_path: str,
        index_code: str = "000300",
        lookback_days: int = 500,
        enable_fundamental: bool = True,
        top_n: int = 30,
        long_only: bool = True,
    ):
        """
        Args:
            factor_library_path: Path to factor_library.json from WF run
            index_code: "000300" (CSI300) or "000905" (CSI500)
            lookback_days: Trading days of history needed for factor computation
            enable_fundamental: Whether to load PE/PB/MV panels
            top_n: Number of stocks in the long portfolio
            long_only: If True, only long positions; if False, long-short
        """
        self.index_code = index_code
        self.lookback_days = lookback_days
        self.enable_fundamental = enable_fundamental
        self.top_n = top_n
        self.long_only = long_only

        # Load factor library
        with open(factor_library_path) as f:
            self._factors = json.load(f)
        logger.info(f"Loaded {len(self._factors)} factors from {factor_library_path}")

        self._dm = None
        self._panels = None

    def _ensure_data(self):
        """Load latest data (cached)."""
        if self._dm is not None:
            return

        from quantevolve.config import DataConfig
        from quantevolve.data.data_manager import DataManager

        # Compute date range: today - lookback to today
        today = pd.Timestamp.now().normalize()
        start = (today - pd.Timedelta(days=int(self.lookback_days * 1.5))).strftime("%Y-%m-%d")
        end = today.strftime("%Y-%m-%d")

        config = DataConfig(
            index_code=self.index_code,
            start_date=start,
            end_date=end,
            enable_extended_fields=self.enable_fundamental,
        )

        self._dm = DataManager(config)
        self._dm.load_universe()

        # Build panels
        self._panels = {
            "open": self._dm.get_panel("open"),
            "high": self._dm.get_panel("high"),
            "low": self._dm.get_panel("low"),
            "close": self._dm.get_panel("close"),
            "volume": self._dm.get_panel("volume"),
            "amount": self._dm.get_panel("amount"),
            "turnover": self._dm.get_panel("turnover"),
        }

        if self.enable_fundamental:
            self._dm.load_universe_extended()
            for f in ["pe_ttm", "pb", "ps", "total_mv", "float_mv"]:
                panel = self._dm.get_extended_panel(f)
                if not panel.empty:
                    common = self._panels["close"].columns.intersection(panel.columns)
                    self._panels[f] = panel[common].reindex(
                        columns=self._panels["close"].columns
                    )

        close = self._panels["close"]
        logger.info(f"Data: {close.shape[0]} days × {close.shape[1]} stocks "
                    f"({close.index[0].date()} → {close.index[-1].date()})")

    def _execute_factor(self, code: str) -> Optional[pd.DataFrame]:
        """Execute a single factor's code against current panels."""
        local_vars = {name: panel.copy() for name, panel in self._panels.items()}
        local_vars["np"] = np
        local_vars["pd"] = pd

        try:
            # Clean imports from LLM-generated code
            lines = code.split("\n")
            lines = [l for l in lines if not l.strip().startswith("import ")
                     and not l.strip().startswith("from ")]
            code_clean = "\n".join(lines)

            global_vars = {
                "__builtins__": {
                    "range": range, "len": len, "sum": sum, "abs": abs,
                    "min": min, "max": max, "float": float, "int": int,
                    "True": True, "False": False, "None": None,
                    "print": lambda *a, **k: None,
                },
                "np": np, "pd": pd,
            }
            exec(code_clean, global_vars, local_vars)

            if "compute_factor" not in local_vars:
                return None

            fn = local_vars["compute_factor"]
            try:
                sig = inspect.signature(fn)
                param_names = list(sig.parameters.keys())
            except (TypeError, ValueError):
                param_names = ["open", "high", "low", "close",
                               "volume", "amount", "turnover"]

            kwargs = {n: self._panels[n] for n in param_names if n in self._panels}
            factor = fn(**kwargs)

            if not isinstance(factor, pd.DataFrame):
                factor = pd.DataFrame(factor)
            if factor.isna().all().all() or factor.std().sum() == 0:
                return None
            return factor

        except Exception as e:
            logger.debug(f"Factor execution failed: {e}")
            return None

    def compute_factors(self) -> Dict[str, pd.DataFrame]:
        """Execute all factors in the library."""
        self._ensure_data()

        factor_values = {}
        for finfo in self._factors:
            fid = finfo["id"]
            fv = self._execute_factor(finfo["code"])
            if fv is not None:
                factor_values[fid] = fv
            else:
                logger.debug(f"Factor {fid} failed")

        logger.info(f"Executed {len(factor_values)}/{len(self._factors)} factors")
        return factor_values

    def generate(self) -> Dict[str, float]:
        """Generate portfolio weights for the latest date.

        Returns:
            Dict mapping stock code to weight (positive = long, negative = short).
            Weights sum to 1.0 for longs (and -1.0 for shorts if long_only=False).
        """
        factor_values = self.compute_factors()
        if not factor_values:
            logger.warning("No valid factors")
            return {}

        # Get last available factor values
        close = self._panels["close"]
        latest_date = close.index[-1]

        # IC-weighted combination using trailing 60-day window
        returns = close.pct_change(1).shift(-1)
        lookback = min(60, len(close) - 1)
        train_slice = slice(-lookback - 1, -1)

        weights = {}
        for fid, fv in factor_values.items():
            # Compute trailing IC for weighting
            fv_train = fv.iloc[train_slice]
            ret_train = returns.iloc[train_slice]
            common_idx = fv_train.index.intersection(ret_train.index)
            if len(common_idx) < 20:
                continue

            # Cross-sectional IC per day, then average
            daily_ic = []
            for d in common_idx:
                f_row = fv_train.loc[d].dropna()
                r_row = ret_train.loc[d].dropna()
                overlap = f_row.index.intersection(r_row.index)
                if len(overlap) > 10:
                    ic = f_row[overlap].corr(r_row[overlap])
                    if not np.isnan(ic):
                        daily_ic.append(ic)

            if daily_ic:
                weights[fid] = np.mean(daily_ic)

        if not weights:
            logger.warning("No factors with valid trailing IC")
            return {}

        # Normalize weights
        total_abs = sum(abs(w) for w in weights.values())
        if total_abs == 0:
            return {}
        norm_weights = {k: v / total_abs for k, v in weights.items()}

        # Compute composite factor for latest date
        composite = pd.Series(0.0, index=close.columns)
        for fid, w in norm_weights.items():
            fv = factor_values[fid]
            if latest_date in fv.index:
                row = fv.loc[latest_date].fillna(0)
                # Cross-sectional rank normalize
                ranked = row.rank(pct=True) - 0.5
                composite += w * ranked

        # Convert to portfolio weights
        if self.long_only:
            # Top N stocks, equal weight
            top_stocks = composite.nlargest(self.top_n)
            port_weights = {s: 1.0 / len(top_stocks) for s in top_stocks.index}
        else:
            # Long top N, short bottom N
            top = composite.nlargest(self.top_n)
            bot = composite.nsmallest(self.top_n)
            port_weights = {}
            for s in top.index:
                port_weights[s] = 1.0 / len(top)
            for s in bot.index:
                port_weights[s] = -1.0 / len(bot)

        # Filter out zero-weight and NaN
        port_weights = {k: v for k, v in port_weights.items()
                        if not np.isnan(v) and abs(v) > 1e-8}

        self._latest_composite = composite
        self._latest_date = latest_date
        self._factor_weights = norm_weights
        self._n_factors_used = len(norm_weights)

        return port_weights

    def print_report(self, weights: Dict[str, float]):
        """Print a human-readable signal report."""
        if not weights:
            print("No signals generated.")
            return

        print(f"\n{'═' * 60}")
        print(f"  QuantEvolve V4 调仓信号")
        print(f"{'═' * 60}")
        print(f"  信号日期:  {self._latest_date.date()}")
        print(f"  因子数:    {self._n_factors_used} / {len(self._factors)}")
        print(f"  标的池:    {self.index_code}")
        print(f"  持仓数:    {len([w for w in weights.values() if w > 0])} 只多头"
              f"{f' + {len([w for w in weights.values() if w < 0])} 只空头' if not self.long_only else ''}")

        # Sort by weight descending
        sorted_w = sorted(weights.items(), key=lambda x: x[1], reverse=True)

        print(f"\n{'─' * 40}")
        if self.long_only:
            print(f"  多头持仓 (Top {self.top_n}, 等权)")
        else:
            print(f"  多头持仓")
        print(f"{'─' * 40}")
        print(f"  {'代码':>8}  {'权重':>8}  {'因子分':>8}")

        for code, w in sorted_w:
            if w > 0:
                score = self._latest_composite.get(code, 0)
                print(f"  {code:>8}  {w:>7.2%}  {score:>8.4f}")

        if not self.long_only:
            shorts = [(c, w) for c, w in sorted_w if w < 0]
            if shorts:
                print(f"\n{'─' * 40}")
                print(f"  空头持仓")
                print(f"{'─' * 40}")
                for code, w in shorts:
                    score = self._latest_composite.get(code, 0)
                    print(f"  {code:>8}  {w:>7.2%}  {score:>8.4f}")

        # Factor weight breakdown
        print(f"\n{'─' * 40}")
        print(f"  因子权重 (按 trailing IC)")
        print(f"{'─' * 40}")
        sorted_fw = sorted(self._factor_weights.items(),
                           key=lambda x: abs(x[1]), reverse=True)
        for fid, fw in sorted_fw[:10]:
            direction = "+" if fw > 0 else "-"
            print(f"  {fid:>20}  {direction}{abs(fw):.3f}")
        if len(sorted_fw) > 10:
            print(f"  ... 及其他 {len(sorted_fw) - 10} 个因子")

        print()

    def to_csv(self, weights: Dict[str, float], path: str):
        """Export weights to CSV."""
        rows = []
        for code, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
            rows.append({
                "date": self._latest_date.date(),
                "code": code,
                "weight": w,
                "composite_score": self._latest_composite.get(code, 0),
            })
        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
        logger.info(f"Weights exported to {path}")
