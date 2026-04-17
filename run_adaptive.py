"""
P1: 自适应动态调权回测

对比:
  A) V2 静态组合 (权重固定在训练期末)
  B) 自适应月度调权 (expanding window, 衰减IC, 类别均衡)

测试区间: 2022-01-01 → 2025-12-31 (全部为OOS)
因子来源: V2因子池123个 (训练期2020-2024)
"""
import sys, os, json
for v in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(v, None)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

plt.rcParams.update({
    "font.family": "Arial Unicode MS", "font.size": 11,
    "axes.unicode_minus": False, "figure.dpi": 150,
})

from quantevolve.config import Config
from quantevolve.data.data_manager import DataManager
from quantevolve.evaluation.backtester import Backtester
from quantevolve.evaluation.metrics import (
    set_ann_factor, information_coefficient, rank_information_coefficient,
    long_short_returns, sharpe_ratio, max_drawdown, calmar_ratio, evaluate_factor,
)
from quantevolve.pool.combiner import FactorCombiner
from quantevolve.pool.adaptive_combiner import AdaptiveCombiner

set_ann_factor(252)

logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level:<7} | {message}")

# ═══ 加载 ═══
config = Config()
config.data.start_date = '2020-01-01'
config.data.end_date = '2025-12-31'
dm = DataManager(config.data)
dm.load_universe()

close = dm.get_panel('close')
returns = dm.get_returns(period=1)
bt = Backtester(dm)

with open("output_v2/factor_pool.json") as f:
    pool = json.load(f)
factors_info = pool["factors"]

logger.info(f"数据: {close.shape[0]}日 × {close.shape[1]}股")
logger.info(f"因子池: {len(factors_info)}个")

# ═══ 执行所有因子 ═══
logger.info("执行因子...")
factor_values = {}
factor_categories = {}
for finfo in factors_info:
    fid = finfo['trajectory_id']
    fv = bt.execute_factor(finfo['code'])
    if fv is not None:
        factor_values[fid] = fv
        factor_categories[fid] = finfo.get('category', 'unknown')
logger.info(f"有效: {len(factor_values)}")

# ═══ 测试区间 ═══
oos_start = pd.Timestamp('2022-01-01')
train_end_static = pd.Timestamp('2024-12-31')

# ═══ 方法A: 静态组合 ═══
logger.info("\n=== 方法A: 静态组合 (权重固定2024-12-31) ===")
static_combiner = FactorCombiner(returns, train_end_static)
comp_static, _ = static_combiner.greedy_forward_select(factor_values, max_factors=15)

# 评估 OOS
static_results = {}
for period, (start, end) in [
    ("2022", (pd.Timestamp('2022-01-01'), pd.Timestamp('2022-12-31'))),
    ("2023", (pd.Timestamp('2023-01-01'), pd.Timestamp('2023-12-31'))),
    ("2024", (pd.Timestamp('2024-01-01'), pd.Timestamp('2024-12-31'))),
    ("2025", (pd.Timestamp('2025-01-01'), pd.Timestamp('2025-12-31'))),
    ("全期", (oos_start, pd.Timestamp('2025-12-31'))),
]:
    if comp_static is None or comp_static.empty:
        continue
    comp_p = comp_static.loc[(comp_static.index >= start) & (comp_static.index <= end)]
    ret_p = returns.loc[(returns.index >= start) & (returns.index <= end)]
    common = comp_p.index.intersection(ret_p.index)
    if len(common) < 20:
        continue
    m = evaluate_factor(comp_p.loc[common], ret_p.loc[common])
    ic = information_coefficient(comp_p.loc[common], ret_p.loc[common])
    ls = long_short_returns(comp_p.loc[common], ret_p.loc[common])
    static_results[period] = {
        **m,
        "ic_ir": ic.mean() / ic.std() if ic.std() > 0 else 0,
        "total_return": (1 + ls).prod() - 1,
    }

# ═══ 方法B: 自适应月度调权 ═══
logger.info("\n=== 方法B: 自适应月度调权 ===")
adaptive = AdaptiveCombiner(
    returns,
    lookback_days=120,
    halflife_days=40,
    rebalance_freq="M",
    max_per_category=5,
    min_trailing_ic=-0.005,
    max_total_factors=15,
)

comp_adaptive, weight_history = adaptive.combine_adaptive(
    factor_values, factor_categories,
    start_date=oos_start,
    end_date=pd.Timestamp('2025-12-31'),
)

adaptive_results = {}
for period, (start, end) in [
    ("2022", (pd.Timestamp('2022-01-01'), pd.Timestamp('2022-12-31'))),
    ("2023", (pd.Timestamp('2023-01-01'), pd.Timestamp('2023-12-31'))),
    ("2024", (pd.Timestamp('2024-01-01'), pd.Timestamp('2024-12-31'))),
    ("2025", (pd.Timestamp('2025-01-01'), pd.Timestamp('2025-12-31'))),
    ("全期", (oos_start, pd.Timestamp('2025-12-31'))),
]:
    r = adaptive.evaluate(comp_adaptive, start, end)
    if r:
        adaptive_results[period] = r

# ═══ 方法C: 自适应 (更激进参数) ═══
logger.info("\n=== 方法C: 自适应激进版 (短lookback, 快衰减) ===")
adaptive_agg = AdaptiveCombiner(
    returns,
    lookback_days=60,        # 更短回看
    halflife_days=20,        # 更快衰减
    max_per_category=3,      # 更严类别限制
    min_trailing_ic=0.0,     # 只用正IC因子
    max_total_factors=10,    # 更少因子
)
comp_agg, wh_agg = adaptive_agg.combine_adaptive(
    factor_values, factor_categories,
    start_date=oos_start,
    end_date=pd.Timestamp('2025-12-31'),
)

agg_results = {}
for period, (start, end) in [
    ("2022", (pd.Timestamp('2022-01-01'), pd.Timestamp('2022-12-31'))),
    ("2023", (pd.Timestamp('2023-01-01'), pd.Timestamp('2023-12-31'))),
    ("2024", (pd.Timestamp('2024-01-01'), pd.Timestamp('2024-12-31'))),
    ("2025", (pd.Timestamp('2025-01-01'), pd.Timestamp('2025-12-31'))),
    ("全期", (oos_start, pd.Timestamp('2025-12-31'))),
]:
    r = adaptive_agg.evaluate(comp_agg, start, end)
    if r:
        agg_results[period] = r

# ═══ 打印对比 ═══
print("\n" + "=" * 80)
print("  静态组合 vs 自适应调权 — 分年度OOS对比")
print("=" * 80)

for period in ["2022", "2023", "2024", "2025", "全期"]:
    s = static_results.get(period, {})
    a = adaptive_results.get(period, {})
    g = agg_results.get(period, {})
    print(f"\n  ── {period} ──")
    print(f"  {'方法':<16} {'IC':>8} {'RankIC':>8} {'Sharpe':>8} {'年化':>8} {'MDD':>8} {'收益':>8}")
    print(f"  {'静态':<16} {s.get('ic_mean',0):>8.4f} {s.get('rank_ic_mean',0):>8.4f} "
          f"{s.get('sharpe',0):>8.2f} {s.get('annual_return',0):>7.2%} {s.get('max_drawdown',0):>7.2%} "
          f"{s.get('total_return',0):>7.2%}")
    print(f"  {'自适应':<16} {a.get('ic_mean',0):>8.4f} {a.get('rank_ic_mean',0):>8.4f} "
          f"{a.get('sharpe',0):>8.2f} {a.get('annual_return',0):>7.2%} {a.get('max_drawdown',0):>7.2%} "
          f"{a.get('total_return',0):>7.2%}")
    print(f"  {'自适应激进':<16} {g.get('ic_mean',0):>8.4f} {g.get('rank_ic_mean',0):>8.4f} "
          f"{g.get('sharpe',0):>8.2f} {g.get('annual_return',0):>7.2%} {g.get('max_drawdown',0):>7.2%} "
          f"{g.get('total_return',0):>7.2%}")

# ═══ 画图 ═══
os.makedirs("output_v2/charts", exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle("静态组合 vs 自适应月度调权 (2022-2025 OOS)", fontsize=16, fontweight="bold")

# 1: 累计收益曲线
ax = axes[0, 0]
for name, comp, color, ls_style in [
    ("静态组合", comp_static, "#999999", "--"),
    ("自适应(120d/40d)", comp_adaptive, "#7209b7", "-"),
    ("自适应激进(60d/20d)", comp_agg, "#e63946", "-"),
]:
    if comp is None or comp.empty:
        continue
    comp_oos = comp.loc[comp.index >= oos_start]
    common = comp_oos.index.intersection(returns.index)
    if len(common) < 20:
        continue
    ls_ret = long_short_returns(comp_oos.loc[common], returns.loc[common])
    cum = (1 + ls_ret).cumprod()
    total = cum.iloc[-1] - 1
    ax.plot(cum.index, cum.values, linewidth=2, color=color, linestyle=ls_style,
            label=f"{name} ({total:+.1%})")

ax.axhline(1, color="black", linewidth=0.5, linestyle="--")
ax.set_ylabel("累计多空收益")
ax.set_title("累计 Long-Short 收益")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# 2: 分年度IC对比
ax = axes[0, 1]
years = ["2022", "2023", "2024", "2025"]
x = np.arange(len(years))
w = 0.25
for i, (name, results, color) in enumerate([
    ("静态", static_results, "#999999"),
    ("自适应", adaptive_results, "#7209b7"),
    ("激进", agg_results, "#e63946"),
]):
    ics = [results.get(y, {}).get("ic_mean", 0) for y in years]
    ax.bar(x + i * w, ics, w, label=name, color=color, alpha=0.8)

ax.set_xticks(x + w)
ax.set_xticklabels(years)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_ylabel("IC")
ax.set_title("分年度 OOS IC")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# 3: 分年度Sharpe对比
ax = axes[1, 0]
for i, (name, results, color) in enumerate([
    ("静态", static_results, "#999999"),
    ("自适应", adaptive_results, "#7209b7"),
    ("激进", agg_results, "#e63946"),
]):
    sharpes = [results.get(y, {}).get("sharpe", 0) for y in years]
    ax.bar(x + i * w, sharpes, w, label=name, color=color, alpha=0.8)

ax.set_xticks(x + w)
ax.set_xticklabels(years)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_ylabel("Sharpe")
ax.set_title("分年度 OOS Sharpe")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# 4: 权重变化热力图 (自适应)
ax = axes[1, 1]
if not weight_history.empty:
    # 展示每月各类别的权重占比
    cat_weights = {}
    for date, row in weight_history.iterrows():
        cats_w = {}
        for fid, w in row.dropna().items():
            cat = factor_categories.get(fid, "other")
            cats_w[cat] = cats_w.get(cat, 0) + abs(w)
        cat_weights[date] = cats_w

    cat_df = pd.DataFrame(cat_weights).T.fillna(0)
    if not cat_df.empty:
        cat_df.plot.area(ax=ax, alpha=0.7, linewidth=0)
        ax.set_ylabel("权重占比")
        ax.set_title("自适应组合 — 各类别权重变化")
        ax.legend(fontsize=7, loc="upper left", ncol=2)
        ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("output_v2/charts/adaptive_comparison.png", bbox_inches="tight")
plt.close()
print("\n✓ output_v2/charts/adaptive_comparison.png")

# ═══ 与论文和WF对比汇总 ═══
print("\n" + "=" * 80)
print("  全方法对比汇总")
print("=" * 80)

best_adaptive = adaptive_results.get("全期", agg_results.get("全期", {}))
best_agg = agg_results.get("全期", {})

print(f"\n  {'方法':<22} {'IC':>8} {'Sharpe':>8} {'年化':>8} {'MDD':>8} {'4年收益':>8}")
print(f"  {'─'*60}")
print(f"  {'论文 QuantaAlpha':<22} {'0.1501':>8} {'N/A':>8} {'27.75%':>8} {'-7.98%':>8} {'N/A':>8}")

s = static_results.get("全期", {})
print(f"  {'V2 静态组合':<22} {s.get('ic_mean',0):>8.4f} {s.get('sharpe',0):>8.2f} "
      f"{s.get('annual_return',0):>7.2%} {s.get('max_drawdown',0):>7.2%} {s.get('total_return',0):>7.2%}")

a = adaptive_results.get("全期", {})
print(f"  {'自适应(120d/40d)':<22} {a.get('ic_mean',0):>8.4f} {a.get('sharpe',0):>8.2f} "
      f"{a.get('annual_return',0):>7.2%} {a.get('max_drawdown',0):>7.2%} {a.get('total_return',0):>7.2%}")

g = agg_results.get("全期", {})
print(f"  {'自适应激进(60d/20d)':<22} {g.get('ic_mean',0):>8.4f} {g.get('sharpe',0):>8.2f} "
      f"{g.get('annual_return',0):>7.2%} {g.get('max_drawdown',0):>7.2%} {g.get('total_return',0):>7.2%}")

print(f"  {'WF滚动进化(22-23)':<22} {'0.0148':>8} {'1.70':>8} {'~20%':>8} {'N/A':>8} {'~45%':>8}")

print("\n" + "=" * 80)
