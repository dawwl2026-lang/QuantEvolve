"""
V2: 复现论文级别表现
关键改进:
  1. Purged 5-fold CV 选因子 (防过拟合)
  2. 20个假设 + 20代进化 (更大搜索空间)
  3. 多样性强制 — 每个假设类别至少2个
  4. 因子组合优化 — IC加权 + 贪心前向选择 + Ridge (复现论文Stage4)
"""
import sys, os, json, time

for v in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(v, None)

from quantevolve.config import Config
from quantevolve.data.data_manager import DataManager
from quantevolve.evaluation.backtester import Backtester
from quantevolve.evaluation.metrics import set_ann_factor, compute_step_rewards
from quantevolve.llm.client import LLMClient
from quantevolve.realization.factor_realizer import FactorRealizer
from quantevolve.evolution.trajectory import Trajectory
from quantevolve.evolution.mutation import MutationOperator
from quantevolve.evolution.crossover import CrossoverOperator
from quantevolve.pool.factor_pool import FactorPool
from quantevolve.pool.combiner import FactorCombiner
from quantevolve.planning.diversified_planner import DiversifiedPlanner
from loguru import logger

import numpy as np
import pandas as pd

# ═══ 配置 ═══
config = Config()
config.data.start_date = '2020-01-01'
config.data.end_date = '2025-12-31'
config.output_dir = 'output_v2'
config.llm.timeout = 300
config.evolution.max_ast_depth = 12
config.evolution.min_ic = 0.003
config.evolution.min_sharpe = -999  # Don't filter by Sharpe, let CV handle it
os.makedirs(config.output_dir, exist_ok=True)

logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level:<7} | {message}")
logger.add(f"{config.output_dir}/quantevolve.log", level="DEBUG", rotation="50 MB")

set_ann_factor(252)

NUM_HYPOTHESES = 20
NUM_GENERATIONS = 20
MUTATION_PER_GEN = 10
CROSSOVER_PER_GEN = 5

start_time = time.time()

# ═══ Stage 1: 加载数据 ═══
logger.info("=" * 60)
logger.info("Stage 1: 加载沪深300数据")
logger.info("=" * 60)
dm = DataManager(config.data)
dm.load_universe()
close = dm.get_panel('close')
logger.info(f"数据: {close.shape[0]}日 × {close.shape[1]}股")
train_end = dm.train_test_split()
logger.info(f"训练: → {train_end.date()} | 测试: {train_end.date()} →")

bt = Backtester(dm, n_folds=5, purge_days=20)
llm = LLMClient(config.llm)
realizer = FactorRealizer(llm, max_ast_depth=12)
mutator = MutationOperator(llm)
crossover_op = CrossoverOperator(llm)

# ═══ Stage 2: 多样化假设 (20个) ═══
logger.info("")
logger.info("=" * 60)
logger.info("Stage 2: 生成多样化假设 (20个)")
logger.info("=" * 60)

planner = DiversifiedPlanner(llm)
hypotheses = planner.generate_hypotheses(
    "A股沪深300多维度alpha因子挖掘。必须覆盖以下全部类别：\n"
    "1. 动量/趋势因子 (价格动量、收益率持续性)\n"
    "2. 反转/均值回归因子 (超跌反弹、过热回调)\n"
    "3. 波动率因子 (日内振幅、波动率变化)\n"
    "4. 流动性/换手率因子 (换手率异常、流动性冲击)\n"
    "5. 量价关系因子 (量价背离、量能确认)\n"
    "6. 微观结构因子 (隔夜缺口、日内模式、上下影线)\n"
    "7. 截面相对强度因子 (行业中性动量、相对强弱)\n"
    "每个类别至少生成2-3个假设，确保全面覆盖。",
    n=NUM_HYPOTHESES
)

with open(f'{config.output_dir}/hypotheses.json', 'w') as f:
    json.dump(hypotheses, f, indent=2, ensure_ascii=False)

# 统计类别分布
cats = {}
for h in hypotheses:
    c = h.get("category", "unknown")
    cats[c] = cats.get(c, 0) + 1
logger.info(f"假设类别分布: {cats}")

# ═══ Stage 3: 因子实现 ═══
logger.info("")
logger.info("=" * 60)
logger.info("Stage 3: 因子实现 (CV评估)")
logger.info("=" * 60)

trajectories = []
traj_counter = 0

for h in hypotheses:
    traj_counter += 1
    tid = f'T{traj_counter:04d}'
    logger.info(f"  实现 {h['id']}: {h['name']} ({h.get('category','')})")
    try:
        result = realizer.realize(h)
    except Exception as e:
        logger.warning(f"    x 失败: {str(e)[:60]}")
        continue
    if result is None:
        logger.warning(f"    x 代码生成失败")
        continue

    # 使用 CV 评估
    metrics = bt.full_evaluate(result['code'])
    if metrics is None:
        logger.warning(f"    x 回测失败")
        continue

    cv_m = metrics['cv']
    train_m = metrics['train']
    test_m = metrics['test']
    rewards = compute_step_rewards(cv_m)  # CV metrics for evolution

    traj = Trajectory(
        id=tid, generation=0, origin='original',
        hypothesis=result['hypothesis'], expression=result['expression'],
        rationale=result['rationale'], code=result['code'],
        ast_depth=result['ast_depth'],
        train_metrics=cv_m,  # Store CV metrics as primary
        test_metrics=test_m,
        step_rewards=rewards, is_valid=True,
    )
    # Also store raw train/test for reporting
    traj_extra = {"train_raw": train_m, "test_raw": test_m}
    trajectories.append(traj)

    logger.info(f"    OK CV_IC={cv_m['ic_mean']:.4f}(std={cv_m.get('ic_cv_std',0):.4f}) "
                f"Sharpe={cv_m['sharpe']:.2f} Score={traj.overall_score:.2f}")

logger.info(f"\n初始轨迹: {len(trajectories)}/{len(hypotheses)} 成功")
all_trajectories = list(trajectories)

# ═══ Stage 4: 进化 ═══
logger.info("")
logger.info("=" * 60)
logger.info(f"Stage 4: 轨迹进化 ({NUM_GENERATIONS}代, CV选择)")
logger.info("=" * 60)

for gen in range(1, NUM_GENERATIONS + 1):
    gen_start = time.time()
    logger.info(f"\n{'─'*50}")
    logger.info(f"Generation {gen}/{NUM_GENERATIONS}")
    logger.info(f"{'─'*50}")

    new_trajs = []
    valid = [t for t in trajectories if t.is_valid]
    if not valid:
        logger.warning("无有效轨迹")
        continue

    valid.sort(key=lambda t: t.overall_score, reverse=True)

    # ── 变异 ──
    mutation_targets = valid[:MUTATION_PER_GEN]
    for parent in mutation_targets:
        try:
            child = mutator.mutate(parent, gen)
        except Exception as e:
            logger.debug(f"    x Mut {parent.id}: {str(e)[:60]}")
            continue
        if child is None:
            continue

        traj_counter += 1
        child.id = f'T{traj_counter:04d}'

        if not child.code and child.hypothesis:
            try:
                r = realizer.realize(child.hypothesis)
            except Exception:
                r = None
            if r:
                child.expression = r['expression']
                child.code = r['code']
                child.ast_depth = r['ast_depth']

        if not child.code:
            continue

        metrics = bt.full_evaluate(child.code)
        if metrics is None:
            continue

        cv_m = metrics['cv']
        child.train_metrics = cv_m
        child.test_metrics = metrics.get('test', {})
        child.step_rewards = compute_step_rewards(cv_m)
        child.is_valid = True
        new_trajs.append(child)
        all_trajectories.append(child)
        logger.info(f"    + {child.id}[mut] CV_IC={cv_m['ic_mean']:.4f} Sharpe={cv_m['sharpe']:.2f} Score={child.overall_score:.2f}")

    # ── 交叉 ──
    valid_for_cross = [t for t in trajectories + new_trajs if t.is_valid]
    if len(valid_for_cross) >= 2:
        pairs = crossover_op.select_parents(valid_for_cross, CROSSOVER_PER_GEN)
        for pa, pb in pairs:
            try:
                child = crossover_op.crossover(pa, pb, gen)
            except Exception:
                continue
            if child is None or not child.code:
                continue

            traj_counter += 1
            child.id = f'T{traj_counter:04d}'
            metrics = bt.full_evaluate(child.code)
            if metrics is None:
                continue

            cv_m = metrics['cv']
            child.train_metrics = cv_m
            child.test_metrics = metrics.get('test', {})
            child.step_rewards = compute_step_rewards(cv_m)
            child.is_valid = True
            new_trajs.append(child)
            all_trajectories.append(child)
            logger.info(f"    + {child.id}[cross] CV_IC={cv_m['ic_mean']:.4f} Sharpe={cv_m['sharpe']:.2f} Score={child.overall_score:.2f}")

    # ── 选择: 保留 top 30 ──
    trajectories = trajectories + new_trajs
    valid_all = [t for t in trajectories if t.is_valid]
    valid_all.sort(key=lambda t: t.overall_score, reverse=True)
    trajectories = valid_all[:30]

    gen_time = time.time() - gen_start
    best = trajectories[0] if trajectories else None
    logger.info(f"\n  Gen {gen}: +{len(new_trajs)}个, 种群={len(trajectories)}, {gen_time/60:.1f}min")
    if best:
        logger.info(f"  最佳: {best.id} Score={best.overall_score:.2f} "
                    f"CV_IC={best.train_metrics.get('ic_mean',0):.4f}")

    # Checkpoint every 5 gens
    if gen % 5 == 0:
        with open(f'{config.output_dir}/checkpoint_gen{gen:02d}.json', 'w') as f:
            json.dump({
                'generation': gen,
                'total_trajectories': len(all_trajectories),
                'population_size': len(trajectories),
            }, f, indent=2, ensure_ascii=False, default=str)

# ═══ Stage 5: 因子池聚合 ═══
logger.info("")
logger.info("=" * 60)
logger.info("Stage 5: 因子池聚合")
logger.info("=" * 60)

pool = FactorPool(config.evolution, config.output_dir)
for t in all_trajectories:
    pool.add_from_trajectory(t, t.generation)

summary = pool.get_summary()
logger.info(f"因子池: {summary['total']}个")
logger.info(f"分级: {summary.get('tiers', {})}")
pool.export()

# ═══ Stage 6: 因子组合优化 (论文核心) ═══
logger.info("")
logger.info("=" * 60)
logger.info("Stage 6: 因子组合优化 (复现论文 IC=0.15)")
logger.info("=" * 60)

returns_panel = dm.get_returns(period=1)
combiner = FactorCombiner(returns_panel, train_end)

# 执行所有入池因子
logger.info("执行因子代码...")
factor_values = {}
pool_factors = json.loads(open(f'{config.output_dir}/factor_pool.json').read())['factors']
for finfo in pool_factors:
    fid = finfo['trajectory_id']
    fv = bt.execute_factor(finfo['code'])
    if fv is not None:
        factor_values[fid] = fv
logger.info(f"有效因子: {len(factor_values)}个")

combination_results = {}

# 方法1: IC加权组合
logger.info("\n--- 方法1: IC加权组合 ---")
comp_ic, weights_ic = combiner.ic_weighted_combine(factor_values)
if not comp_ic.empty:
    eval_ic = combiner.evaluate_composite(comp_ic)
    combination_results['ic_weighted'] = eval_ic
    logger.info(f"  Train: IC={eval_ic['train'].get('ic_mean',0):.4f} Sharpe={eval_ic['train'].get('sharpe',0):.2f}")
    logger.info(f"  Test:  IC={eval_ic['test'].get('ic_mean',0):.4f} Sharpe={eval_ic['test'].get('sharpe',0):.2f}")

# 方法2: 贪心前向选择
logger.info("\n--- 方法2: 贪心前向选择 ---")
comp_greedy, selected_ids = combiner.greedy_forward_select(factor_values, max_factors=30)
if not comp_greedy.empty:
    eval_greedy = combiner.evaluate_composite(comp_greedy)
    combination_results['greedy'] = eval_greedy
    logger.info(f"  选中 {len(selected_ids)} 个因子")
    logger.info(f"  Train: IC={eval_greedy['train'].get('ic_mean',0):.4f} Sharpe={eval_greedy['train'].get('sharpe',0):.2f}")
    logger.info(f"  Test:  IC={eval_greedy['test'].get('ic_mean',0):.4f} Sharpe={eval_greedy['test'].get('sharpe',0):.2f}")

# 方法3: Ridge组合
logger.info("\n--- 方法3: Ridge组合 ---")
comp_ridge, weights_ridge = combiner.ridge_combine(factor_values, alpha=1.0)
if comp_ridge is not None and not comp_ridge.empty:
    eval_ridge = combiner.evaluate_composite(comp_ridge)
    combination_results['ridge'] = eval_ridge
    logger.info(f"  Train: IC={eval_ridge['train'].get('ic_mean',0):.4f} Sharpe={eval_ridge['train'].get('sharpe',0):.2f}")
    logger.info(f"  Test:  IC={eval_ridge['test'].get('ic_mean',0):.4f} Sharpe={eval_ridge['test'].get('sharpe',0):.2f}")

# ═══ 最终报告 ═══
elapsed = time.time() - start_time

logger.info("")
logger.info("=" * 70)
logger.info("最终报告 (V2: CV + 因子组合)")
logger.info("=" * 70)
logger.info(f"总耗时: {elapsed/60:.1f} 分钟")
logger.info(f"有效因子: {len(all_trajectories)} 个轨迹, {summary['total']} 入池")

# 单因子排行
valid_final = sorted([t for t in all_trajectories if t.is_valid],
                     key=lambda t: t.overall_score, reverse=True)
logger.info(f"\n--- 单因子 Top 10 (CV评估) ---")
logger.info(f"{'Rank':>4} {'ID':<8} {'来源':<8} {'CV_IC':>8} {'CV_Sharpe':>10} {'OOS_IC':>8} {'Score':>8}")
for i, t in enumerate(valid_final[:10], 1):
    oos_ic = t.test_metrics.get('ic_mean', 0)
    logger.info(f"{i:>4} {t.id:<8} {t.origin:<8} {t.train_metrics.get('ic_mean',0):>8.4f} "
                f"{t.train_metrics.get('sharpe',0):>10.2f} {oos_ic:>8.4f} {t.overall_score:>8.2f}")

# 组合因子对比
logger.info(f"\n--- 因子组合表现 ---")
logger.info(f"{'方法':<16} {'Train IC':>10} {'Test IC':>10} {'Train Sharpe':>13} {'Test Sharpe':>12} {'Test ARR':>10} {'Test MDD':>10}")
for name, evals in combination_results.items():
    tr = evals.get('train', {})
    te = evals.get('test', {})
    logger.info(f"{name:<16} {tr.get('ic_mean',0):>10.4f} {te.get('ic_mean',0):>10.4f} "
                f"{tr.get('sharpe',0):>13.2f} {te.get('sharpe',0):>12.2f} "
                f"{te.get('annual_return',0):>9.2%} {te.get('max_drawdown',0):>9.2%}")

# 与论文对比
logger.info(f"\n--- 与 QuantaAlpha 论文对比 ---")
best_combo_name = max(combination_results, key=lambda k: combination_results[k].get('train',{}).get('ic_mean',0)) if combination_results else None
if best_combo_name:
    bc_train = combination_results[best_combo_name]['train']
    bc_test = combination_results[best_combo_name]['test']
    logger.info(f"{'指标':<14} {'论文':>10} {'本框架Train':>12} {'本框架Test':>12}")
    logger.info(f"{'IC':<14} {'0.1501':>10} {bc_train.get('ic_mean',0):>12.4f} {bc_test.get('ic_mean',0):>12.4f}")
    logger.info(f"{'年化超额':<14} {'27.75%':>10} {bc_train.get('annual_return',0):>11.2%} {bc_test.get('annual_return',0):>11.2%}")
    logger.info(f"{'最大回撤':<14} {'-7.98%':>10} {bc_train.get('max_drawdown',0):>11.2%} {bc_test.get('max_drawdown',0):>11.2%}")
    calmar_train = bc_train.get('calmar', 0)
    calmar_test = bc_test.get('calmar', 0)
    logger.info(f"{'Calmar':<14} {'3.48':>10} {calmar_train:>12.2f} {calmar_test:>12.2f}")
    logger.info(f"{'因子池':<14} {'~350':>10} {summary['total']:>12} {'—':>12}")

# 保存
with open(f'{config.output_dir}/all_trajectories.json', 'w') as f:
    json.dump([t.to_dict() for t in all_trajectories], f, indent=2, ensure_ascii=False, default=str)

with open(f'{config.output_dir}/combination_results.json', 'w') as f:
    # Convert numpy to native for JSON
    def convert(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)
    json.dump(combination_results, f, indent=2, default=convert)

logger.info(f"\n结果已保存到 {config.output_dir}/")
logger.info("=" * 70)
