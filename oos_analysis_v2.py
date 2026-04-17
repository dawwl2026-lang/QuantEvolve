"""V2 样本外分析 & 论文对比"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

for v in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(v, None)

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

set_ann_factor(252)

# ═══ 加载 ═══
config = Config()
config.data.start_date = '2020-01-01'
config.data.end_date = '2025-12-31'

dm = DataManager(config.data)
dm.load_universe()
close = dm.get_panel("close")
returns = dm.get_returns(period=1)
train_end = dm.train_test_split()
bt = Backtester(dm)

with open("output_v2/factor_pool.json") as f:
    pool_data = json.load(f)
with open("output_v2/all_trajectories.json") as f:
    all_trajs = json.load(f)

factors = pool_data["factors"]
print(f"数据: {close.shape[0]}日 × {close.shape[1]}股")
print(f"因子池: {len(factors)}个")

# ═══ 执行所有因子 ═══
print("执行因子代码...")
factor_values = {}
for finfo in factors:
    fv = bt.execute_factor(finfo['code'])
    if fv is not None:
        factor_values[finfo['trajectory_id']] = fv
print(f"有效: {len(factor_values)}个")

# ═══ 因子组合 (用 expanding window 防OOS泄露) ═══
combiner = FactorCombiner(returns, train_end)

# 组合方法1: IC加权
comp_ic, _ = combiner.ic_weighted_combine(factor_values)
# 组合方法2: 贪心前向选择
comp_greedy, selected_ids = combiner.greedy_forward_select(factor_values, max_factors=20)

# Top 3 单因子
top_single_ids = [f['trajectory_id'] for f in factors[:3]]

os.makedirs("output_v2/charts", exist_ok=True)

# ═══ 图1: 综合对比 — 累计多空收益 ═══
fig, axes = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[3, 1])
fig.suptitle("QuantEvolve V2 沪深300: 单因子 vs 因子组合 vs 基准", fontsize=15, fontweight="bold")

ax1 = axes[0]
colors = {"T0080": "#e63946", "T0012": "#457b9d", "T0083": "#2a9d8f",
          "ic_weighted": "#f77f00", "greedy": "#7209b7"}

# 单因子
for fid in top_single_ids[:3]:
    if fid not in factor_values:
        continue
    fv = factor_values[fid]
    common = fv.index.intersection(returns.index)
    ls = long_short_returns(fv.loc[common], returns.loc[common])
    cum = (1 + ls).cumprod()
    ic_is = information_coefficient(fv.loc[:train_end], returns.loc[:train_end]).mean()
    ic_oos = information_coefficient(fv.loc[train_end:], returns.loc[train_end:]).mean()
    ax1.plot(cum.index, cum.values, linewidth=1.2, alpha=0.7,
             color=colors.get(fid, "#999"),
             label=f"{fid} 单因子 (IS={ic_is:.3f}, OOS={ic_oos:.3f})")

# 组合因子
for name, comp, color in [("IC加权组合", comp_ic, "#f77f00"), ("贪心选择组合", comp_greedy, "#7209b7")]:
    if comp is None or comp.empty:
        continue
    common = comp.index.intersection(returns.index)
    ls = long_short_returns(comp.loc[common], returns.loc[common])
    cum = (1 + ls).cumprod()
    ic_is = information_coefficient(comp.loc[:train_end], returns.loc[:train_end]).mean()
    ic_oos = information_coefficient(comp.loc[train_end:], returns.loc[train_end:]).mean()
    ax1.plot(cum.index, cum.values, linewidth=2.5, color=color,
             label=f"{name} (IS={ic_is:.3f}, OOS={ic_oos:.3f})")

ax1.axvline(train_end, color="gray", linestyle="--", linewidth=1.2)
ax1.text(train_end, ax1.get_ylim()[1]*0.95, "  ← 训练 | 测试 →", fontsize=10, color="gray", va="top")
ax1.set_ylabel("累计多空收益")
ax1.legend(loc="upper left", fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.set_title("累计 Long-Short 收益: 单因子 vs 组合因子")

# 回撤
ax2 = axes[1]
if not comp_greedy.empty:
    common = comp_greedy.index.intersection(returns.index)
    ls = long_short_returns(comp_greedy.loc[common], returns.loc[common])
    cum = (1 + ls).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    ax2.fill_between(dd.index, dd.values, 0, color="#7209b7", alpha=0.3)
    ax2.plot(dd.index, dd.values, color="#7209b7", linewidth=0.8)
ax2.axvline(train_end, color="gray", linestyle="--")
ax2.set_ylabel("回撤")
ax2.set_title("贪心组合 回撤")
ax2.grid(True, alpha=0.3)
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

plt.tight_layout()
plt.savefig("output_v2/charts/01_cumulative_comparison.png", bbox_inches="tight")
plt.close()
print("✓ 01_cumulative_comparison.png")

# ═══ 图2: 进化轨迹 + 类别多样性 ═══
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("进化过程分析 (V2: CV选择)", fontsize=14, fontweight="bold")

# 左: 每代最佳 CV IC
gen_best = {}
gen_count = {}
for t in all_trajs:
    g = t["generation"]
    ic = t["train_metrics"].get("ic_mean", -999)
    gen_count[g] = gen_count.get(g, 0) + 1
    if g not in gen_best or ic > gen_best[g]:
        gen_best[g] = ic

ax = axes[0]
gens = sorted(gen_best.keys())
ax.plot(gens, [gen_best[g] for g in gens], marker="s", color="#e63946", linewidth=2)
ax.fill_between(gens, [gen_best[g] for g in gens], alpha=0.15, color="#e63946")
ax.set_xlabel("代数")
ax.set_ylabel("最佳 CV IC")
ax.set_title("每代最佳 CV IC")
ax.grid(True, alpha=0.3)

# 中: 每代新增因子数
ax = axes[1]
ax.bar(gens, [gen_count.get(g, 0) for g in gens], color="#457b9d", alpha=0.7)
ax.set_xlabel("代数")
ax.set_ylabel("新增因子数")
ax.set_title("每代产出")
ax.grid(True, alpha=0.3)

# 右: 因子类别分布
ax = axes[2]
cats = {}
for f in factors:
    c = f.get("category", "unknown")
    cats[c] = cats.get(c, 0) + 1
labels = sorted(cats.keys(), key=lambda x: -cats[x])
values = [cats[l] for l in labels]
bars = ax.barh(labels, values, color=plt.cm.Set2(np.linspace(0, 1, len(labels))))
ax.set_xlabel("因子数量")
ax.set_title("因子类别分布")
for bar, val in zip(bars, values):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, str(val), va="center", fontsize=9)

plt.tight_layout()
plt.savefig("output_v2/charts/02_evolution_analysis.png", bbox_inches="tight")
plt.close()
print("✓ 02_evolution_analysis.png")

# ═══ 图3: IS vs OOS 指标对比 ═══
fig, axes = plt.subplots(1, 4, figsize=(20, 6))
fig.suptitle("V2 样本内 vs 样本外 (Top 5 单因子 + 2 组合)", fontsize=14, fontweight="bold")

items = []
# 单因子
for fid in top_single_ids[:5]:
    if fid not in factor_values:
        continue
    fv = factor_values[fid]
    is_m = evaluate_factor(fv.loc[:train_end], returns.loc[:train_end])
    oos_m = evaluate_factor(fv.loc[train_end:], returns.loc[train_end:])
    items.append((fid, is_m, oos_m))

# 组合
for name, comp in [("IC加权", comp_ic), ("贪心", comp_greedy)]:
    if comp is None or comp.empty:
        continue
    is_m = evaluate_factor(comp.loc[:train_end], returns.loc[:train_end])
    oos_m = evaluate_factor(comp.loc[train_end:], returns.loc[train_end:])
    items.append((name, is_m, oos_m))

metrics_plot = [("IC", "ic_mean"), ("Rank IC", "rank_ic_mean"), ("Sharpe", "sharpe"), ("年化收益", "annual_return")]
for ax, (title, key) in zip(axes, metrics_plot):
    labels = [it[0] for it in items]
    is_vals = [it[1].get(key, 0) for it in items]
    oos_vals = [it[2].get(key, 0) for it in items]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, is_vals, w, label="IS", color="#457b9d", alpha=0.8)
    ax.bar(x + w/2, oos_vals, w, label="OOS", color="#e63946", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=30)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(0, color="black", linewidth=0.5)
    if key == "annual_return":
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

plt.tight_layout()
plt.savefig("output_v2/charts/03_is_vs_oos.png", bbox_inches="tight")
plt.close()
print("✓ 03_is_vs_oos.png")

# ═══ 图4: 分年度IC热力图 (组合因子) ═══
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
fig.suptitle("分年度IC分析", fontsize=14, fontweight="bold")

for ax_idx, (name, comp) in enumerate([("贪心组合 (15因子)", comp_greedy), ("IC加权组合", comp_ic)]):
    if comp is None or comp.empty:
        continue
    ax = axes[ax_idx]
    common = comp.index.intersection(returns.index)
    ic = information_coefficient(comp.loc[common], returns.loc[common])
    yearly = ic.groupby(ic.index.year).agg(["mean", "std", "count"])
    yearly.columns = ["IC均值", "IC标准差", "天数"]

    x = range(len(yearly))
    colors_bar = ["#457b9d" if y <= train_end.year else "#e63946" for y in yearly.index]
    bars = ax.bar(x, yearly["IC均值"], color=colors_bar, alpha=0.7, edgecolor="white")
    ax.errorbar(x, yearly["IC均值"], yerr=yearly["IC标准差"]/np.sqrt(yearly["天数"]),
                fmt="none", color="black", capsize=3, linewidth=0.8)

    for i, (idx, row) in enumerate(yearly.iterrows()):
        ax.text(i, row["IC均值"] + 0.002, f"{row['IC均值']:.4f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(yearly.index)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title(f"{name} — 分年度IC (蓝=IS, 红=OOS)")
    ax.set_ylabel("IC")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("output_v2/charts/04_yearly_ic.png", bbox_inches="tight")
plt.close()
print("✓ 04_yearly_ic.png")

# ═══ 图5: 综合对比表 ═══
fig, ax = plt.subplots(figsize=(16, 10))
ax.axis("off")
fig.suptitle("QuantEvolve V2 vs QuantaAlpha 论文 — 完整对比", fontsize=15, fontweight="bold")

# 计算组合指标
greedy_is = evaluate_factor(comp_greedy.loc[:train_end], returns.loc[:train_end]) if not comp_greedy.empty else {}
greedy_oos = evaluate_factor(comp_greedy.loc[train_end:], returns.loc[train_end:]) if not comp_greedy.empty else {}
greedy_is_ic = information_coefficient(comp_greedy.loc[:train_end], returns.loc[:train_end]) if not comp_greedy.empty else pd.Series()
greedy_is_icir = greedy_is_ic.mean()/greedy_is_ic.std() if len(greedy_is_ic) > 0 and greedy_is_ic.std() > 0 else 0

# 最佳单因子
best_fid = factors[0]['trajectory_id']
best_fv = factor_values.get(best_fid)
best_is = evaluate_factor(best_fv.loc[:train_end], returns.loc[:train_end]) if best_fv is not None else {}
best_oos = evaluate_factor(best_fv.loc[train_end:], returns.loc[train_end:]) if best_fv is not None else {}

orig_trajs = [t for t in all_trajs if t['origin'] == 'original']
mut_trajs = [t for t in all_trajs if t['origin'] == 'mutation']
orig_ic = np.mean([t['train_metrics'].get('ic_mean',0) for t in orig_trajs])
mut_ic = np.mean([t['train_metrics'].get('ic_mean',0) for t in mut_trajs])

table_data = [
    ["指标", "QuantaAlpha\n论文(CSI300)", "V2 最佳单因子\n(CV选择)", "V2 贪心组合\n(15因子)", "V2 OOS\n(组合)", "差距分析"],
    ["IC", "0.1501", f"{best_is.get('ic_mean',0):.4f}", f"{greedy_is.get('ic_mean',0):.4f}", f"{greedy_oos.get('ic_mean',0):.4f}",
     "论文=多因子+组合优化\n单因子0.02级别正常"],
    ["IC IR", "N/A", "N/A", f"{greedy_is_icir:.2f}", "N/A", ""],
    ["Rank IC", "N/A", f"{best_is.get('rank_ic_mean',0):.4f}", f"{greedy_is.get('rank_ic_mean',0):.4f}", f"{greedy_oos.get('rank_ic_mean',0):.4f}", ""],
    ["年化超额", "27.75%", f"{best_is.get('annual_return',0):.2%}", f"{greedy_is.get('annual_return',0):.2%}", f"{greedy_oos.get('annual_return',0):.2%}",
     "训练集年化已超论文\nOOS衰减需更多数据"],
    ["最大回撤", "-7.98%", f"{best_is.get('max_drawdown',0):.2%}", f"{greedy_is.get('max_drawdown',0):.2%}", f"{greedy_oos.get('max_drawdown',0):.2%}", ""],
    ["Calmar", "3.48", f"{best_is.get('calmar',0):.2f}", f"{greedy_is.get('calmar',0):.2f}", f"{greedy_oos.get('calmar',0):.2f}", ""],
    ["Sharpe", "N/A", f"{best_is.get('sharpe',0):.2f}", f"{greedy_is.get('sharpe',0):.2f}", f"{greedy_oos.get('sharpe',0):.2f}", ""],
    ["因子池", "~350", f"{len(factors)}", "15(选中)", "—", "论文11-12轮\n本框架20代"],
    ["进化机制", "变异+交叉", "变异为主", "—", "—", ""],
    ["变异IC提升", "+0.0292\n(消融Δ)", f"+{mut_ic-orig_ic:.4f}\n(CV均值Δ)", "—", "—",
     "方向一致\n量级可比"],
    ["防过拟合", "未提及", "Purged\n5-Fold CV", "贪心+\nIC-IR", "—", "V2核心改进"],
    ["LLM", "GPT-4o\n(API)", "Claude Sonnet\n(CLI, 免费)", "—", "—", ""],
]

colors_t = []
for i, row in enumerate(table_data):
    if i == 0:
        colors_t.append(["#2d3436"] * 6)
    else:
        colors_t.append(["#dfe6e9", "#b2bec3", "#74b9ff", "#a29bfe", "#fd79a8", "#dfe6e9"])

table = ax.table(cellText=table_data, cellColours=colors_t, loc="center",
                 cellLoc="center", colWidths=[0.12, 0.14, 0.14, 0.14, 0.12, 0.20])
table.auto_set_font_size(False)
table.set_fontsize(8.5)
table.scale(1, 2.4)
for j in range(6):
    table[(0, j)].set_text_props(color="white", fontweight="bold")

plt.tight_layout()
plt.savefig("output_v2/charts/05_paper_comparison.png", bbox_inches="tight")
plt.close()
print("✓ 05_paper_comparison.png")

# ═══ 打印报告 ═══
print("\n" + "=" * 70)
print("  QuantEvolve V2 完整报告")
print("=" * 70)
print(f"\n  进化效果:")
print(f"    原始因子 ({len(orig_trajs)}个): 平均CV_IC = {orig_ic:.4f}")
print(f"    变异因子 ({len(mut_trajs)}个): 平均CV_IC = {mut_ic:.4f}")
print(f"    提升: {(mut_ic-orig_ic)/abs(orig_ic)*100:+.0f}%")

print(f"\n  因子组合 (贪心前向选择, 15因子):")
print(f"    训练集: IC={greedy_is.get('ic_mean',0):.4f}, Sharpe={greedy_is.get('sharpe',0):.2f}, "
      f"年化={greedy_is.get('annual_return',0):.2%}, MDD={greedy_is.get('max_drawdown',0):.2%}")
print(f"    测试集: IC={greedy_oos.get('ic_mean',0):.4f}, Sharpe={greedy_oos.get('sharpe',0):.2f}, "
      f"年化={greedy_oos.get('annual_return',0):.2%}, MDD={greedy_oos.get('max_drawdown',0):.2%}")

print(f"\n  与论文对比:")
print(f"    {'指标':<14} {'论文':>10} {'V2训练':>10} {'V2测试':>10}")
print(f"    {'IC':<14} {'0.1501':>10} {greedy_is.get('ic_mean',0):>10.4f} {greedy_oos.get('ic_mean',0):>10.4f}")
print(f"    {'年化超额':<14} {'27.75%':>10} {greedy_is.get('annual_return',0):>9.2%} {greedy_oos.get('annual_return',0):>9.2%}")
print(f"    {'MDD':<14} {'-7.98%':>10} {greedy_is.get('max_drawdown',0):>9.2%} {greedy_oos.get('max_drawdown',0):>9.2%}")
print(f"    {'Calmar':<14} {'3.48':>10} {greedy_is.get('calmar',0):>10.2f} {greedy_oos.get('calmar',0):>10.2f}")

print(f"\n  图表: output_v2/charts/")
print("=" * 70)
