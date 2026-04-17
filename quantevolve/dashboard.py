"""Simple text-based dashboard for reviewing mining results."""

import json
import sys
from pathlib import Path


def show_dashboard(output_dir: str = "output"):
    """Display factor pool summary and top factors."""
    pool_path = Path(output_dir) / "factor_pool.json"
    if not pool_path.exists():
        print(f"No factor pool found at {pool_path}")
        print("Run: python -m quantevolve.mine first")
        return

    with open(pool_path) as f:
        data = json.load(f)

    summary = data["summary"]
    factors = data["factors"]

    print("=" * 70)
    print("  QuantEvolve Factor Pool Dashboard")
    print("=" * 70)
    print(f"\n  Total factors: {summary['total']}")
    print(f"  Tier distribution: {summary.get('tiers', {})}")
    print(f"  Category distribution: {summary.get('categories', {})}")
    print(f"  Average IC: {summary.get('avg_ic', 0):.4f}")
    print(f"  Best IC: {summary.get('best_ic', 0):.4f}")
    print(f"  Avg Composite Score: {summary.get('avg_composite', 0):.2f}")

    print(f"\n{'─' * 70}")
    print(f"  Top 20 Factors")
    print(f"{'─' * 70}")
    print(f"  {'Rank':>4} {'ID':<12} {'Tier':>4} {'IC':>8} {'RankIC':>8} "
          f"{'Sharpe':>8} {'Calmar':>8} {'Score':>8}")
    print(f"  {'─'*4} {'─'*12} {'─'*4} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")

    for i, f in enumerate(factors[:20], 1):
        print(f"  {i:>4} {f['trajectory_id']:<12} {f['tier']:>4} "
              f"{f['ic_mean']:>8.4f} {f['rank_ic_mean']:>8.4f} "
              f"{f['sharpe']:>8.2f} {f['calmar']:>8.2f} {f['composite_score']:>8.2f}")

    if factors:
        print(f"\n{'─' * 70}")
        print(f"  Best Factor Detail")
        print(f"{'─' * 70}")
        best = factors[0]
        print(f"  ID: {best['trajectory_id']}")
        print(f"  Tier: {best['tier']}")
        print(f"  Category: {best['category']}")
        print(f"  Hypothesis: {best['hypothesis']}")
        print(f"  Expression: {best['expression']}")
        print(f"\n  Code:")
        for line in best['code'].split('\n'):
            print(f"    {line}")

    print()


if __name__ == "__main__":
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "output"
    show_dashboard(output_dir)
