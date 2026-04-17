#!/usr/bin/env python3
"""
带交易成本的回测验证.

读取 Walk-Forward OOS 收益序列, 叠加换仓成本, 计算净收益.

A股交易成本参考:
  - 佣金: 万2.5 (双边)
  - 印花税: 千1 (卖出单边)
  - 冲击成本: 依据换手率估算 (沪深300约 10-30bp)
  - 每窗口切换时全仓换一次

用法:
    python3 backtest_with_costs.py
    python3 backtest_with_costs.py --dir output_wf_v4_run2
    python3 backtest_with_costs.py --commission 0.0003 --slippage 0.002
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_oos_returns(output_dir: str) -> pd.Series:
    """Load OOS returns from a WF run."""
    csv_path = Path(output_dir) / "oos_returns.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        if isinstance(df, pd.DataFrame):
            return df.iloc[:, 0]
        return df
    raise FileNotFoundError(f"未找到 {csv_path}")


def load_wf_windows(output_dir: str) -> list:
    """Load window definitions."""
    with open(Path(output_dir) / "walkforward_results.json") as f:
        return json.load(f)["windows"]


def estimate_turnover_per_window(windows: list) -> dict:
    """Estimate turnover at each window boundary.

    At each window switch, the factor model changes → portfolio rebalances.
    Assume:
      - First window: 100% turnover (建仓)
      - Subsequent windows: 50-80% turnover depending on factor overlap
      - Within window: monthly rebalance ~30% turnover
    """
    turnovers = {}
    for i, w in enumerate(windows):
        wid = w["window_id"]
        if w.get("n_factors", 0) == 0:
            turnovers[wid] = 0
            continue

        test_start = pd.Timestamp(w["test_start"])
        test_end = pd.Timestamp(w["test_end"])
        n_months = max(1, (test_end - test_start).days / 30)

        # Window-switch turnover
        switch_turnover = 1.0 if i == 0 else 0.6

        # Monthly rebalance within window
        monthly_turnover = 0.3 * n_months

        turnovers[wid] = switch_turnover + monthly_turnover

    return turnovers


def backtest_with_costs(
    oos_returns: pd.Series,
    windows: list,
    commission_rate: float = 0.00025,  # 万2.5 单边
    stamp_tax: float = 0.001,          # 千1 卖出
    slippage: float = 0.001,           # 10bp 冲击
    top_n: int = 30,
) -> dict:
    """Apply trading costs to OOS returns.

    Cost model:
      单次换仓成本 = (买佣金 + 卖佣金 + 卖印花税 + 双边冲击) × 换仓比例
                    = (0.025% + 0.025% + 0.1% + 0.1%) × turnover_pct
                    ≈ 0.25% per 100% turnover
    """
    one_way_cost = commission_rate + slippage  # 买入成本
    sell_cost = commission_rate + stamp_tax + slippage  # 卖出成本
    round_trip_cost = one_way_cost + sell_cost  # 双边

    turnovers = estimate_turnover_per_window(windows)

    # Distribute costs across window test periods
    costs_series = pd.Series(0.0, index=oos_returns.index)

    for w in windows:
        wid = w["window_id"]
        if turnovers.get(wid, 0) == 0:
            continue

        test_start = pd.Timestamp(w["test_start"])
        test_end = pd.Timestamp(w["test_end"])
        mask = (costs_series.index >= test_start) & (costs_series.index <= test_end)
        n_days = mask.sum()

        if n_days == 0:
            continue

        # Total cost for this window
        total_turnover = turnovers[wid]
        total_cost = total_turnover * round_trip_cost

        # Spread evenly across trading days in this window
        daily_cost = total_cost / n_days
        costs_series[mask] = daily_cost

    # Net returns
    net_returns = oos_returns - costs_series

    # Metrics
    gross_cum = (1 + oos_returns).cumprod()
    net_cum = (1 + net_returns).cumprod()

    def sharpe(r):
        if r.std() == 0:
            return 0
        return r.mean() / r.std() * np.sqrt(252)

    def mdd(cum):
        peak = cum.expanding().max()
        dd = (cum - peak) / peak
        return dd.min()

    def annual_ret(cum, n_days):
        if n_days == 0 or cum.iloc[-1] <= 0:
            return 0
        return cum.iloc[-1] ** (252 / n_days) - 1

    n = len(oos_returns)
    total_cost_pct = costs_series.sum() * 100

    return {
        "gross": {
            "total_return": gross_cum.iloc[-1] - 1,
            "annual_return": annual_ret(gross_cum, n),
            "sharpe": sharpe(oos_returns),
            "mdd": mdd(gross_cum),
            "calmar": annual_ret(gross_cum, n) / abs(mdd(gross_cum)) if mdd(gross_cum) != 0 else 0,
        },
        "net": {
            "total_return": net_cum.iloc[-1] - 1,
            "annual_return": annual_ret(net_cum, n),
            "sharpe": sharpe(net_returns),
            "mdd": mdd(net_cum),
            "calmar": annual_ret(net_cum, n) / abs(mdd(net_cum)) if mdd(net_cum) != 0 else 0,
        },
        "costs": {
            "total_cost_pct": total_cost_pct,
            "annual_cost_pct": total_cost_pct / (n / 252),
            "round_trip_cost": round_trip_cost,
            "total_turnover": sum(turnovers.values()),
        },
        "n_days": n,
        "gross_cum": gross_cum,
        "net_cum": net_cum,
    }


def print_report(result: dict, run_name: str):
    print(f"\n{'═' * 60}")
    print(f"  交易成本回测: {run_name}")
    print(f"{'═' * 60}")
    print(f"  OOS 天数: {result['n_days']}")
    print(f"  单次双边成本: {result['costs']['round_trip_cost']:.3%}")
    print(f"  总换手率: {result['costs']['total_turnover']:.1f} 次")
    print(f"  总交易成本: {result['costs']['total_cost_pct']:.2f}%")
    print(f"  年化成本: {result['costs']['annual_cost_pct']:.2f}%")

    print(f"\n{'─' * 40}")
    print(f"  {'指标':<14} {'税前':>10} {'税后':>10} {'成本侵蚀':>10}")
    print(f"{'─' * 40}")

    g = result["gross"]
    n = result["net"]

    metrics = [
        ("累计收益", "total_return", True),
        ("年化收益", "annual_return", True),
        ("Sharpe", "sharpe", False),
        ("最大回撤", "mdd", True),
        ("Calmar", "calmar", False),
    ]

    for label, key, is_pct in metrics:
        gv = g[key]
        nv = n[key]
        diff = gv - nv
        if is_pct:
            print(f"  {label:<14} {gv:>9.2%} {nv:>9.2%} {diff:>9.2%}")
        else:
            print(f"  {label:<14} {gv:>10.2f} {nv:>10.2f} {diff:>10.2f}")

    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", nargs="*",
                        help="WF 输出目录 (可多个)")
    parser.add_argument("--commission", type=float, default=0.00025,
                        help="单边佣金率 (default: 0.025%%)")
    parser.add_argument("--stamp-tax", type=float, default=0.001,
                        help="印花税率 (default: 0.1%%)")
    parser.add_argument("--slippage", type=float, default=0.001,
                        help="单边冲击成本 (default: 0.1%%)")
    args = parser.parse_args()

    if args.dir:
        dirs = args.dir
    else:
        dirs = sorted(str(p.parent) for p in
                       Path(".").glob("output_wf_v4*/oos_returns.csv"))

    if not dirs:
        print("[!] 未找到 WF 结果目录")
        return

    all_results = []
    for d in dirs:
        try:
            oos = load_oos_returns(d)
            windows = load_wf_windows(d)
        except Exception as e:
            print(f"[!] {d}: {e}")
            continue

        result = backtest_with_costs(
            oos, windows,
            commission_rate=args.commission,
            stamp_tax=args.stamp_tax,
            slippage=args.slippage,
        )
        print_report(result, d)
        all_results.append((d, result))

    # Summary across runs
    if len(all_results) >= 2:
        print(f"\n{'═' * 60}")
        print(f"  多运行汇总 (税后)")
        print(f"{'═' * 60}")
        print(f"  {'Run':<25} {'年化(税后)':>12} {'Sharpe':>8} {'MDD':>8} {'Calmar':>8}")
        print(f"  {'─' * 65}")

        annuals = []
        sharpes = []
        for name, r in all_results:
            n = r["net"]
            print(f"  {name:<25} {n['annual_return']:>11.2%} {n['sharpe']:>8.2f} "
                  f"{n['mdd']:>8.2%} {n['calmar']:>8.2f}")
            annuals.append(n["annual_return"])
            sharpes.append(n["sharpe"])

        print(f"  {'─' * 65}")
        print(f"  {'平均':<25} {np.mean(annuals):>11.2%} {np.mean(sharpes):>8.2f}")
        print()


if __name__ == "__main__":
    main()
