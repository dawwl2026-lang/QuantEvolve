#!/usr/bin/env python3
"""
V4 Walk-Forward 多次运行汇总报告.

读取多个 output_wf_v4* 目录的 walkforward_results.json, 汇总对比.

用法:
    python3 wf_multi_run_report.py
    python3 wf_multi_run_report.py output_wf_v4 output_wf_v4_run2 output_wf_v4_run3
"""
import json
import sys
from pathlib import Path

import numpy as np


def load_wf_result(output_dir: str) -> dict:
    p = Path(output_dir) / "walkforward_results.json"
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def main():
    # Find all WF V4 runs
    if len(sys.argv) > 1:
        dirs = sys.argv[1:]
    else:
        dirs = sorted(str(p.parent) for p in Path(".").glob("output_wf_v4*/walkforward_results.json"))

    if not dirs:
        print("[!] 未找到 WF V4 结果目录")
        return

    runs = []
    for d in dirs:
        r = load_wf_result(d)
        if r and r.get("oos_metrics"):
            runs.append({"dir": d, **r})

    if not runs:
        print("[!] 没有有效的运行结果")
        return

    print(f"\n{'═' * 70}")
    print(f"  V4 Walk-Forward 多次运行汇总 ({len(runs)} 次)")
    print(f"{'═' * 70}")

    # Per-run summary
    print(f"\n{'Run':<25} {'OOS IC':>9} {'Sharpe':>8} {'年化':>9} {'MDD':>8} "
          f"{'Calmar':>8} {'累计':>9} {'窗口':>5}")
    print(f"{'─' * 90}")

    all_ics = []
    all_sharpes = []
    all_annuals = []
    all_mdds = []
    all_calmars = []
    all_totals = []

    for run in runs:
        oos = run["oos_metrics"]
        n_active = sum(1 for w in run["windows"]
                       if w.get("test_ic", 0) != 0)
        name = run["dir"]

        ic = oos.get("ic_mean", 0)
        sh = oos.get("sharpe", 0)
        ar = oos.get("annual_return", 0)
        md = oos.get("max_drawdown", 0)
        ca = oos.get("calmar", 0)
        tr = oos.get("total_return", 0)

        print(f"{name:<25} {ic:>9.4f} {sh:>8.2f} {ar:>8.2%} {md:>8.2%} "
              f"{ca:>8.2f} {tr:>8.2%} {n_active:>3}/{len(run['windows'])}")

        all_ics.append(ic)
        all_sharpes.append(sh)
        all_annuals.append(ar)
        all_mdds.append(md)
        all_calmars.append(ca)
        all_totals.append(tr)

    # Average
    if len(runs) >= 2:
        print(f"{'─' * 90}")
        print(f"{'平均':<25} {np.mean(all_ics):>9.4f} {np.mean(all_sharpes):>8.2f} "
              f"{np.mean(all_annuals):>8.2%} {np.mean(all_mdds):>8.2%} "
              f"{np.mean(all_calmars):>8.2f} {np.mean(all_totals):>8.2%}")
        print(f"{'标准差':<25} {np.std(all_ics):>9.4f} {np.std(all_sharpes):>8.2f} "
              f"{np.std(all_annuals):>8.2%} {np.std(all_mdds):>8.2%} "
              f"{np.std(all_calmars):>8.2f} {np.std(all_totals):>8.2%}")

    # Per-window breakdown
    max_windows = max(len(r["windows"]) for r in runs)
    print(f"\n{'─' * 70}")
    print(f"  逐窗口 OOS IC 对比")
    print(f"{'─' * 70}")

    header = f"{'窗口':<8}"
    for run in runs:
        name = run["dir"].replace("output_wf_v4", "").strip("_") or "run1"
        header += f" {name:>12}"
    if len(runs) >= 2:
        header += f" {'平均':>10}"
    print(header)

    for wi in range(max_windows):
        row = f"W{wi+1:<7}"
        ics_this = []
        for run in runs:
            windows = run["windows"]
            if wi < len(windows):
                ic = windows[wi].get("test_ic", 0)
                row += f" {ic:>12.4f}"
                if ic != 0:
                    ics_this.append(ic)
            else:
                row += f" {'—':>12}"

        if len(runs) >= 2 and ics_this:
            row += f" {np.mean(ics_this):>10.4f}"
        print(row)

    # Comparison with V3 and paper
    print(f"\n{'═' * 70}")
    print(f"  与 V3 WF / 论文对比")
    print(f"{'═' * 70}")

    avg_ic = np.mean(all_ics)
    avg_sh = np.mean(all_sharpes)
    avg_ar = np.mean(all_annuals)
    avg_md = np.mean(all_mdds)
    avg_ca = np.mean(all_calmars)

    print(f"{'指标':<14} {'论文':>10} {'V3 REPORT':>10} {'V4 WF 平均':>12}")
    print(f"{'OOS IC':<14} {'0.1501':>10} {'0.0148':>10} {avg_ic:>12.4f}")
    print(f"{'年化超额':<14} {'27.75%':>10} {'~20%':>10} {avg_ar:>11.2%}")
    print(f"{'Sharpe':<14} {'N/A':>10} {'1.70':>10} {avg_sh:>12.2f}")
    print(f"{'MDD':<14} {'-7.98%':>10} {'—':>10} {avg_md:>11.2%}")
    print(f"{'Calmar':<14} {'3.48':>10} {'—':>10} {avg_ca:>12.2f}")
    print()


if __name__ == "__main__":
    main()
