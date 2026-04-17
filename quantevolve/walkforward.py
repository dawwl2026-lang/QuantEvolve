"""
Walk-Forward Optimization Engine

Solves the OOS decay problem by re-evolving factors on rolling windows:
  - Train window: 2 years of data for factor evolution
  - Predict window: 3 months forward OOS prediction
  - Step: slide forward 3 months, repeat

Each window runs a mini-evolution (fewer generations) and selects factors
via CV within that window. The OOS predictions from each window are
stitched together to form a continuous, truly out-of-sample equity curve.
"""

import json
import os
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from quantevolve.config import Config
from quantevolve.data.data_manager import DataManager
from quantevolve.evaluation.backtester import Backtester
from quantevolve.evaluation.metrics import (
    set_ann_factor, compute_step_rewards, evaluate_factor,
    information_coefficient, rank_information_coefficient,
    long_short_returns, sharpe_ratio, max_drawdown, calmar_ratio,
)
from quantevolve.llm.client import LLMClient
from quantevolve.planning.diversified_planner import DiversifiedPlanner
from quantevolve.realization.factor_realizer import FactorRealizer
from quantevolve.evolution.mutation import MutationOperator
from quantevolve.evolution.crossover import CrossoverOperator
from quantevolve.evolution.trajectory import Trajectory
from quantevolve.pool.combiner import FactorCombiner


@dataclass
class WalkForwardWindow:
    """A single walk-forward window."""
    window_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    # Results
    n_factors: int = 0
    n_selected: int = 0
    train_ic: float = 0.0
    test_ic: float = 0.0
    test_sharpe: float = 0.0
    test_return: float = 0.0


class WalkForwardEngine:
    """Walk-forward rolling evolution engine."""

    def __init__(
        self,
        dm: DataManager,
        llm: LLMClient,
        config: Config,
        train_months: int = 24,
        test_months: int = 3,
        step_months: int = 3,
        n_hypotheses: int = 10,
        n_generations: int = 8,
        mutations_per_gen: int = 6,
        crossovers_per_gen: int = 3,
        output_dir: str = "output_wf",
        enable_fundamental: bool = False,
    ):
        self.dm = dm
        self.llm = llm
        self.config = config
        self.train_months = train_months
        self.test_months = test_months
        self.step_months = step_months
        self.n_hypotheses = n_hypotheses
        self.n_generations = n_generations
        self.mutations_per_gen = mutations_per_gen
        self.crossovers_per_gen = crossovers_per_gen
        self.output_dir = output_dir
        self.enable_fundamental = enable_fundamental
        os.makedirs(output_dir, exist_ok=True)

        self.close = dm.get_panel("close")
        self.returns = dm.get_returns(period=1)

        self.realizer = FactorRealizer(llm, max_ast_depth=12)
        self.mutator = MutationOperator(llm)
        self.crossover_op = CrossoverOperator(llm)
        enable_flow = getattr(config.data, "enable_flow_fields", False)
        self.planner = DiversifiedPlanner(
            llm, enable_fundamental=enable_fundamental, enable_flow=enable_flow
        )

        # Factor library: accumulate good factors across windows
        # V4.1: capped at max_library_size, with IC-decay eviction
        self._factor_library: Dict[str, dict] = {}
        self._max_library_size = 30
        self._library_max_age = 4  # evict factors older than this many windows

    def _update_library(self, all_trajectories: list, current_window_id: int):
        """Update factor library with eviction policy (V4.1).

        Policy:
          1. Add top factors from current window (IC > 0.005)
          2. Age-out factors older than max_age windows
          3. If over capacity, evict lowest-IC factors
        """
        # Add top new factors
        top_trajs = sorted(
            [t for t in all_trajectories if t.is_valid],
            key=lambda t: t.overall_score, reverse=True
        )[:10]

        added = 0
        for t in top_trajs:
            ic = t.train_metrics.get('ic_mean', 0)
            if ic > 0.005 and t.id not in self._factor_library:
                self._factor_library[t.id] = {
                    'code': t.code,
                    'hypothesis': t.hypothesis,
                    'expression': t.expression,
                    'ic': ic,
                    'added_window': current_window_id,
                }
                added += 1

        # Age-out: remove factors added more than max_age windows ago
        aged_out = [
            fid for fid, finfo in self._factor_library.items()
            if current_window_id - finfo.get('added_window', 0) > self._library_max_age
        ]
        for fid in aged_out:
            del self._factor_library[fid]

        # Capacity cap: if still over limit, evict lowest-IC
        if len(self._factor_library) > self._max_library_size:
            sorted_lib = sorted(
                self._factor_library.items(),
                key=lambda x: x[1].get('ic', 0)
            )
            n_evict = len(self._factor_library) - self._max_library_size
            for fid, _ in sorted_lib[:n_evict]:
                del self._factor_library[fid]

            logger.info(f"  因子库容量控制: 淘汰 {n_evict} 个低IC因子, "
                        f"当前 {len(self._factor_library)}/{self._max_library_size}")

        if added or aged_out:
            logger.info(f"  因子库更新: +{added} 新增, -{len(aged_out)} 过期, "
                        f"库存 {len(self._factor_library)}")

    def build_windows(self) -> List[WalkForwardWindow]:
        """Build rolling windows from the data range."""
        all_dates = self.close.index
        data_start = all_dates[0]
        data_end = all_dates[-1]

        windows = []
        wid = 0
        train_start = data_start

        while True:
            train_end = train_start + pd.DateOffset(months=self.train_months)
            test_start = train_end
            test_end = test_start + pd.DateOffset(months=self.test_months)

            # Snap to actual trading dates
            train_end_actual = all_dates[all_dates <= train_end][-1] if len(all_dates[all_dates <= train_end]) > 0 else None
            test_start_actual = all_dates[all_dates > train_end_actual][0] if train_end_actual is not None and len(all_dates[all_dates > train_end_actual]) > 0 else None
            test_end_actual = all_dates[all_dates <= test_end][-1] if len(all_dates[all_dates <= test_end]) > 0 else None

            if train_end_actual is None or test_start_actual is None or test_end_actual is None:
                break
            if test_start_actual >= data_end:
                break

            wid += 1
            windows.append(WalkForwardWindow(
                window_id=wid,
                train_start=all_dates[all_dates >= train_start][0],
                train_end=train_end_actual,
                test_start=test_start_actual,
                test_end=min(test_end_actual, data_end),
            ))

            train_start = train_start + pd.DateOffset(months=self.step_months)

        return windows

    def run_window(
        self,
        window: WalkForwardWindow,
        direction: str,
        reuse_library: bool = True,
    ) -> Tuple[Optional[pd.DataFrame], WalkForwardWindow]:
        """Run evolution for a single window and return OOS composite factor."""
        logger.info(f"\n{'═'*60}")
        logger.info(f"Window {window.window_id}: Train {window.train_start.date()} → {window.train_end.date()} "
                     f"| Test {window.test_start.date()} → {window.test_end.date()}")
        logger.info(f"{'═'*60}")

        # Slice data for this window
        train_mask = (self.close.index >= window.train_start) & (self.close.index <= window.train_end)
        test_mask = (self.close.index >= window.test_start) & (self.close.index <= window.test_end)

        train_close = self.close.loc[train_mask]
        train_returns = self.returns.loc[train_mask]
        test_returns = self.returns.loc[test_mask]

        if len(train_close) < 120 or len(test_returns) < 20:
            logger.warning(f"  数据不足: train={len(train_close)}, test={len(test_returns)}")
            return None, window

        # Create a window-specific backtester
        # We use the full data for factor computation but evaluate only on window slices
        bt = Backtester(self.dm, n_folds=3, purge_days=10)

        # ── Phase 1: Generate hypotheses ──
        logger.info(f"  生成 {self.n_hypotheses} 个假设...")
        hypotheses = self.planner.generate_hypotheses(direction, n=self.n_hypotheses)

        # ── Phase 2: Realize factors ──
        trajectories = []
        traj_counter = 0

        for h in hypotheses:
            traj_counter += 1
            try:
                result = self.realizer.realize(h)
            except Exception:
                continue
            if result is None:
                continue

            fv = bt.execute_factor(result['code'])
            if fv is None:
                continue

            # Evaluate on THIS window's train period
            fv_train = fv.loc[train_mask]
            common = fv_train.index.intersection(train_returns.index)
            if len(common) < 60:
                continue

            metrics = evaluate_factor(fv_train.loc[common], train_returns.loc[common])
            rewards = compute_step_rewards(metrics)

            traj = Trajectory(
                id=f"W{window.window_id}_T{traj_counter:03d}",
                generation=0, origin='original',
                hypothesis=result['hypothesis'], expression=result['expression'],
                code=result['code'], ast_depth=result['ast_depth'],
                train_metrics=metrics, step_rewards=rewards, is_valid=True,
            )
            trajectories.append(traj)

        # Also evaluate factors from library (carry-forward)
        # V4.1: re-evaluate on new window's train data and evict IC < 0
        if reuse_library and self._factor_library:
            lib_size_before = len(self._factor_library)
            evicted = []
            logger.info(f"  重用因子库: {lib_size_before} 个历史因子")
            for fid, finfo in list(self._factor_library.items()):
                fv = bt.execute_factor(finfo['code'])
                if fv is None:
                    evicted.append(fid)
                    continue
                fv_train = fv.loc[train_mask]
                common = fv_train.index.intersection(train_returns.index)
                if len(common) < 60:
                    evicted.append(fid)
                    continue
                metrics = evaluate_factor(fv_train.loc[common], train_returns.loc[common])
                new_ic = metrics.get('ic_mean', 0)

                # Evict factors that have decayed (IC < 0 on new window)
                if new_ic < 0:
                    evicted.append(fid)
                    continue

                # Update stored IC to the new window's value
                finfo['ic'] = new_ic

                rewards = compute_step_rewards(metrics)
                traj = Trajectory(
                    id=f"W{window.window_id}_LIB_{fid}",
                    generation=0, origin='library',
                    hypothesis=finfo.get('hypothesis', {}),
                    expression=finfo.get('expression', ''),
                    code=finfo['code'],
                    train_metrics=metrics, step_rewards=rewards, is_valid=True,
                )
                trajectories.append(traj)

            # Remove evicted factors
            for fid in evicted:
                self._factor_library.pop(fid, None)
            if evicted:
                logger.info(f"  因子库淘汰: {len(evicted)} 个 IC 衰减因子 "
                            f"({lib_size_before} → {len(self._factor_library)})")

        logger.info(f"  初始因子: {len(trajectories)} 个")

        if len(trajectories) < 2:
            logger.warning("  因子太少，跳过")
            return None, window

        # ── Phase 3: Mini-evolution ──
        all_trajectories = list(trajectories)
        for gen in range(1, self.n_generations + 1):
            valid = sorted([t for t in trajectories if t.is_valid],
                           key=lambda t: t.overall_score, reverse=True)
            new_trajs = []

            # Mutations
            for parent in valid[:self.mutations_per_gen]:
                try:
                    child = self.mutator.mutate(parent, gen)
                except Exception:
                    continue
                if child is None:
                    continue
                traj_counter += 1
                child.id = f"W{window.window_id}_T{traj_counter:03d}"

                if not child.code and child.hypothesis:
                    try:
                        r = self.realizer.realize(child.hypothesis)
                    except Exception:
                        continue
                    if r:
                        child.code = r['code']
                        child.expression = r['expression']

                if not child.code:
                    continue

                fv = bt.execute_factor(child.code)
                if fv is None:
                    continue
                fv_train = fv.loc[train_mask]
                common = fv_train.index.intersection(train_returns.index)
                if len(common) < 60:
                    continue

                metrics = evaluate_factor(fv_train.loc[common], train_returns.loc[common])
                child.train_metrics = metrics
                child.step_rewards = compute_step_rewards(metrics)
                child.is_valid = True
                new_trajs.append(child)
                all_trajectories.append(child)

            # Crossovers
            valid_cross = [t for t in trajectories + new_trajs if t.is_valid]
            if len(valid_cross) >= 2:
                pairs = self.crossover_op.select_parents(valid_cross, self.crossovers_per_gen)
                for pa, pb in pairs:
                    try:
                        child = self.crossover_op.crossover(pa, pb, gen)
                    except Exception:
                        continue
                    if child is None or not child.code:
                        continue
                    traj_counter += 1
                    child.id = f"W{window.window_id}_T{traj_counter:03d}"

                    fv = bt.execute_factor(child.code)
                    if fv is None:
                        continue
                    fv_train = fv.loc[train_mask]
                    common = fv_train.index.intersection(train_returns.index)
                    if len(common) < 60:
                        continue

                    metrics = evaluate_factor(fv_train.loc[common], train_returns.loc[common])
                    child.train_metrics = metrics
                    child.step_rewards = compute_step_rewards(metrics)
                    child.is_valid = True
                    new_trajs.append(child)
                    all_trajectories.append(child)

            trajectories = sorted(
                [t for t in trajectories + new_trajs if t.is_valid],
                key=lambda t: t.overall_score, reverse=True
            )[:20]

            if new_trajs:
                best = trajectories[0]
                logger.info(f"    Gen {gen}: +{len(new_trajs)}, best={best.id} IC={best.train_metrics.get('ic_mean',0):.4f}")

        # ── Phase 4: Half-life filter + Combine and predict ──
        logger.info(f"  总因子: {len(all_trajectories)}, 半衰期筛选+组合...")

        from quantevolve.evaluation.metrics import filter_by_halflife

        # Execute all valid factors
        factor_values = {}
        for t in all_trajectories:
            if not t.is_valid:
                continue
            fv = bt.execute_factor(t.code)
            if fv is not None:
                factor_values[t.id] = fv

        # Half-life filter: keep only factors with persistent IC
        n_before = len(factor_values)
        filtered = filter_by_halflife(factor_values, train_returns, min_halflife=3)
        # Fallback: if filter removes too many, relax or skip
        if len(filtered) >= 3:
            factor_values = filtered
            logger.info(f"  半衰期筛选: {n_before} → {len(factor_values)} (>=3天)")
        else:
            logger.info(f"  半衰期筛选跳过 (仅{len(filtered)}个通过, 保留全部{n_before}个)")

        if len(factor_values) < 2:
            logger.warning("  有效因子不足")
            return None, window

        # Combine using train period, then apply to test period
        combiner = FactorCombiner(
            self.returns.loc[train_mask | test_mask],
            window.train_end
        )

        # Greedy selection (more robust for small windows)
        composite, selected = combiner.greedy_forward_select(
            factor_values, max_factors=15, min_marginal_ic=0.002
        )

        if composite is None or composite.empty:
            # Fallback to IC-weighted
            composite, _ = combiner.ic_weighted_combine(factor_values)

        if composite is None or composite.empty:
            return None, window

        # Evaluate
        test_composite = composite.loc[test_mask]
        common_test = test_composite.index.intersection(test_returns.index)

        if len(common_test) < 10:
            return None, window

        test_ic = information_coefficient(test_composite.loc[common_test], test_returns.loc[common_test])
        test_ls = long_short_returns(test_composite.loc[common_test], test_returns.loc[common_test])

        window.n_factors = len(all_trajectories)
        window.n_selected = len(selected) if selected else len(factor_values)

        # Compute train IC using index intersection (composite may have fewer rows)
        comp_train = composite.loc[
            (composite.index >= window.train_start) & (composite.index <= window.train_end)
        ]
        if len(comp_train) > 30:
            train_ret_slice = train_returns.loc[comp_train.index.intersection(train_returns.index)]
            comp_train_aligned = comp_train.loc[train_ret_slice.index]
            window.train_ic = information_coefficient(comp_train_aligned, train_ret_slice).mean()
        else:
            window.train_ic = 0.0
        window.test_ic = test_ic.mean()
        window.test_sharpe = sharpe_ratio(test_ls)
        window.test_return = (1 + test_ls).prod() - 1

        logger.info(f"  结果: Train IC={window.train_ic:.4f} → Test IC={window.test_ic:.4f}, "
                     f"Test Sharpe={window.test_sharpe:.2f}, Test Return={window.test_return:.2%}")

        # Update factor library with eviction (V4.1)
        self._update_library(all_trajectories, window.window_id)

        # Return OOS composite for stitching
        return composite.loc[test_mask], window

    def run(self, direction: str) -> Dict:
        """Run full walk-forward optimization."""
        start_time = time.time()
        windows = self.build_windows()
        logger.info(f"Walk-Forward: {len(windows)} 个滚动窗口")
        logger.info(f"训练窗口: {self.train_months}个月, 预测: {self.test_months}个月, 步进: {self.step_months}个月")

        all_oos_composites = []
        all_oos_returns = []
        window_results = []

        for w_idx, w in enumerate(windows):
            try:
                oos_composite, w_result = self.run_window(w, direction)
            except Exception as e:
                logger.error(f"Window {w.window_id} failed: {e}")
                window_results.append(w)
                # Rate limit cooldown: wait before next window to avoid API throttling
                import time as _time
                logger.info(f"  Cooldown 120s before next window (rate limit protection)")
                _time.sleep(120)
                continue
            window_results.append(w_result)

            # Brief cooldown between successful windows too
            if w_idx < len(windows) - 1:
                import time as _time
                _time.sleep(30)

            if oos_composite is not None and not oos_composite.empty:
                all_oos_composites.append(oos_composite)
                # Compute OOS LS returns for this window
                test_mask = (self.returns.index >= w.test_start) & (self.returns.index <= w.test_end)
                test_ret = self.returns.loc[test_mask]
                common = oos_composite.index.intersection(test_ret.index)
                if len(common) > 0:
                    ls = long_short_returns(oos_composite.loc[common], test_ret.loc[common])
                    all_oos_returns.append(ls)

            # Incremental save: persist after each window so we can recover from interruption
            try:
                partial_save = {
                    "windows": [
                        {k: str(v) if isinstance(v, pd.Timestamp) else v
                         for k, v in vars(wr).items()}
                        for wr in window_results
                    ],
                    "completed_windows": len(window_results),
                    "factor_library_size": len(self._factor_library),
                    "elapsed_minutes": (time.time() - start_time) / 60,
                }
                with open(f"{self.output_dir}/walkforward_partial.json", "w") as f:
                    json.dump(partial_save, f, indent=2, ensure_ascii=False, default=str)
            except Exception as e:
                logger.debug(f"Partial save failed: {e}")

        # Stitch together all OOS returns
        if all_oos_returns:
            stitched_returns = pd.concat(all_oos_returns).sort_index()
            # Remove duplicates (overlapping windows)
            stitched_returns = stitched_returns[~stitched_returns.index.duplicated(keep='first')]
            cum_returns = (1 + stitched_returns).cumprod()
        else:
            stitched_returns = pd.Series()
            cum_returns = pd.Series()

        elapsed = time.time() - start_time

        # Compute overall OOS metrics
        oos_metrics = {}
        if len(stitched_returns) > 30:
            oos_metrics = {
                'ic_mean': np.mean([w.test_ic for w in window_results if w.test_ic != 0]),
                'sharpe': sharpe_ratio(stitched_returns),
                'annual_return': cum_returns.iloc[-1] ** (252 / len(stitched_returns)) - 1 if len(stitched_returns) > 0 else 0,
                'max_drawdown': max_drawdown(cum_returns),
                'calmar': calmar_ratio(stitched_returns),
                'total_return': cum_returns.iloc[-1] - 1 if len(cum_returns) > 0 else 0,
                'n_days': len(stitched_returns),
            }

        result = {
            'windows': [vars(w) for w in window_results],
            'oos_metrics': oos_metrics,
            'stitched_returns': stitched_returns,
            'cum_returns': cum_returns,
            'elapsed_minutes': elapsed / 60,
            'factor_library_size': len(self._factor_library),
        }

        # Save
        save_data = {
            'windows': [{k: str(v) if isinstance(v, pd.Timestamp) else v
                         for k, v in vars(w).items()} for w in window_results],
            'oos_metrics': {k: float(v) if isinstance(v, (np.floating, float)) else v
                           for k, v in oos_metrics.items()},
            'elapsed_minutes': elapsed / 60,
            'factor_library_size': len(self._factor_library),
        }
        with open(f'{self.output_dir}/walkforward_results.json', 'w') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False, default=str)

        if len(stitched_returns) > 0:
            stitched_returns.to_csv(f'{self.output_dir}/oos_returns.csv')

        # Export factor library (for signal generation)
        if self._factor_library:
            lib_export = []
            for fid, finfo in self._factor_library.items():
                lib_export.append({
                    'id': fid,
                    'code': finfo['code'],
                    'expression': finfo.get('expression', ''),
                    'hypothesis': finfo.get('hypothesis', {}),
                    'train_ic': finfo.get('ic', 0),
                })
            with open(f'{self.output_dir}/factor_library.json', 'w') as f:
                json.dump(lib_export, f, indent=2, ensure_ascii=False)
            logger.info(f"Factor library exported: {len(lib_export)} factors → "
                        f"{self.output_dir}/factor_library.json")

        return result
