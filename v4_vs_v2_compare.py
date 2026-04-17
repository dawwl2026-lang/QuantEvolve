"""V4 vs V2 对比报告生成器.

读取 output_v4 和 output_v2 (或 output_v4_control) 的运行结果, 输出对比表.

用法:
    python3 v4_vs_v2_compare.py
    python3 v4_vs_v2_compare.py --v4 output_v4 --v2 output_v2
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load_run(output_dir: str) -> dict:
    """读取一次运行的全部结果."""
    base = Path(output_dir)
    if not base.exists():
        return {}

    out = {"dir": output_dir}

    # 假设
    p = base / "hypotheses.json"
    if p.exists():
        out["hypotheses"] = json.loads(p.read_text())

    # 因子池
    p = base / "factor_pool.json"
    if p.exists():
        out["pool"] = json.loads(p.read_text())

    # 全部轨迹
    p = base / "all_trajectories.json"
    if p.exists():
        out["trajectories"] = json.loads(p.read_text())

    # 组合结果
    p = base / "combination_results.json"
    if p.exists():
        out["combinations"] = json.loads(p.read_text())

    return out


def category_breakdown(trajectories: list) -> dict:
    """按类别统计轨迹."""
    by_cat = {}
    for t in trajectories:
        if not t.get("is_valid"):
            continue
        cat = (t.get("hypothesis") or {}).get("category", "unknown")
        ic = (t.get("train_metrics") or {}).get("ic_mean", 0)
        oos_ic = (t.get("test_metrics") or {}).get("ic_mean", 0)
        by_cat.setdefault(cat, []).append({"cv_ic": ic, "oos_ic": oos_ic})
    return by_cat


def print_run_summary(run: dict, label: str):
    print(f"\n{'═' * 60}")
    print(f"  {label}: {run.get('dir', '?')}")
    print(f"{'═' * 60}")

    if "hypotheses" in run:
        cats = {}
        for h in run["hypotheses"]:
            c = h.get("category", "unknown")
            cats[c] = cats.get(c, 0) + 1
        print(f"假设类别分布: {cats}")

    if "trajectories" in run:
        valid = [t for t in run["trajectories"] if t.get("is_valid")]
        print(f"有效轨迹: {len(valid)} / {len(run['trajectories'])}")

        if valid:
            ics = [t["train_metrics"].get("ic_mean", 0) for t in valid]
            oos_ics = [t["test_metrics"].get("ic_mean", 0) for t in valid]
            print(f"  CV IC:  mean={np.mean(ics):.4f}, max={max(ics):.4f}")
            print(f"  OOS IC: mean={np.mean(oos_ics):.4f}, max={max(oos_ics):.4f}")
            print(f"  OOS IC>0 比例: "
                  f"{sum(1 for x in oos_ics if x > 0)}/{len(oos_ics)} "
                  f"({100*sum(1 for x in oos_ics if x > 0)/len(oos_ics):.0f}%)")

    if "pool" in run:
        pool = run["pool"]
        print(f"因子池: {pool.get('total', 0)} 个, "
              f"分级: {pool.get('summary', {}).get('tiers', {})}")

    if "combinations" in run:
        combos = run["combinations"]
        print(f"\n--- 组合结果 ---")
        print(f"{'方法':<14} {'Train IC':>10} {'Test IC':>10} "
              f"{'Train Sharpe':>13} {'Test Sharpe':>12}")
        for name, evals in combos.items():
            tr = evals.get("train", {})
            te = evals.get("test", {})
            print(f"{name:<14} {tr.get('ic_mean', 0):>10.4f} "
                  f"{te.get('ic_mean', 0):>10.4f} "
                  f"{tr.get('sharpe', 0):>13.2f} "
                  f"{te.get('sharpe', 0):>12.2f}")


def category_diff(v4_trajs: list, v2_trajs: list):
    """对比 V4 与 V2 的类别覆盖与表现."""
    v4_cat = category_breakdown(v4_trajs)
    v2_cat = category_breakdown(v2_trajs)

    all_cats = sorted(set(v4_cat.keys()) | set(v2_cat.keys()))

    print(f"\n{'═' * 60}")
    print("  类别表现对比 (CV IC)")
    print(f"{'═' * 60}")
    print(f"{'类别':<22} {'V4 #':>6} {'V4 mean IC':>12} "
          f"{'V2 #':>6} {'V2 mean IC':>12}")
    for cat in all_cats:
        v4_list = v4_cat.get(cat, [])
        v2_list = v2_cat.get(cat, [])
        v4_n = len(v4_list)
        v2_n = len(v2_list)
        v4_ic = np.mean([x["cv_ic"] for x in v4_list]) if v4_list else 0
        v2_ic = np.mean([x["cv_ic"] for x in v2_list]) if v2_list else 0
        marker = " ★" if cat in ("valuation", "size", "quality", "value_momentum") else ""
        print(f"{cat:<22} {v4_n:>6} {v4_ic:>12.4f} "
              f"{v2_n:>6} {v2_ic:>12.4f}{marker}")
    print("  ★ = V4 新增的基本面/规模类别")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4", default="output_v4", help="V4 输出目录")
    parser.add_argument("--v2", default="output_v2", help="V2 输出目录")
    args = parser.parse_args()

    v4 = load_run(args.v4)
    v2 = load_run(args.v2)

    if not v4 and not v2:
        print("[!] 两个目录都为空")
        return
    if not v4:
        print(f"[!] V4 目录 '{args.v4}' 为空, 仅显示 V2")
        print_run_summary(v2, "V2")
        return
    if not v2:
        print(f"[!] V2 目录 '{args.v2}' 为空, 仅显示 V4")
        print_run_summary(v4, "V4")
        return

    print_run_summary(v2, "V2 (基线: 仅量价)")
    print_run_summary(v4, "V4 (基本面增强)")

    if "trajectories" in v4 and "trajectories" in v2:
        category_diff(v4["trajectories"], v2["trajectories"])

    # 关键指标对比
    print(f"\n{'═' * 60}")
    print("  关键指标 V4 vs V2")
    print(f"{'═' * 60}")

    def best_combo(run, metric="ic_mean", split="test"):
        best = None
        best_val = float("-inf")
        for name, evals in run.get("combinations", {}).items():
            v = evals.get(split, {}).get(metric, float("-inf"))
            if v > best_val:
                best_val = v
                best = name
        return best, best_val

    v4_best_oos, v4_oos_ic = best_combo(v4, "ic_mean", "test")
    v2_best_oos, v2_oos_ic = best_combo(v2, "ic_mean", "test")
    v4_best_oos_s, v4_oos_sharpe = best_combo(v4, "sharpe", "test")
    v2_best_oos_s, v2_oos_sharpe = best_combo(v2, "sharpe", "test")

    print(f"  最佳 OOS IC:")
    print(f"    V4: {v4_oos_ic:.4f} ({v4_best_oos})")
    print(f"    V2: {v2_oos_ic:.4f} ({v2_best_oos})")
    if v4_oos_ic > v2_oos_ic:
        print(f"    [+] V4 提升 {(v4_oos_ic - v2_oos_ic):.4f}")

    print(f"  最佳 OOS Sharpe:")
    print(f"    V4: {v4_oos_sharpe:.2f} ({v4_best_oos_s})")
    print(f"    V2: {v2_oos_sharpe:.2f} ({v2_best_oos_s})")


if __name__ == "__main__":
    main()
