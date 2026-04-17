"""全量运行脚本: 沪深300, 10个假设, 15代进化"""
import sys, os, json, time

# 绕过代理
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
from quantevolve.planning.diversified_planner import DiversifiedPlanner
from loguru import logger

# ═══ 配置 ═══
config = Config()
config.data.start_date = '2020-01-01'
config.data.end_date = '2025-12-31'
config.output_dir = 'output_full'
config.llm.timeout = 300  # 5分钟超时
os.makedirs(config.output_dir, exist_ok=True)

logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level:<7} | {message}")
logger.add(f"{config.output_dir}/quantevolve.log", level="DEBUG", rotation="50 MB")

set_ann_factor(252)

NUM_HYPOTHESES = 10
NUM_GENERATIONS = 15
MUTATION_PER_GEN = 8
CROSSOVER_PER_GEN = 4

start_time = time.time()

# ═══ Stage 1: 加载数据 ═══
logger.info("=" * 60)
logger.info("Stage 1: 加载沪深300数据")
logger.info("=" * 60)
dm = DataManager(config.data)
dm.load_universe()
close = dm.get_panel('close')
logger.info(f"数据面板: {close.shape[0]} 交易日 × {close.shape[1]} 只股票")
logger.info(f"时间范围: {close.index[0]} → {close.index[-1]}")
train_end = dm.train_test_split()
logger.info(f"训练/测试分割: {train_end}")

bt = Backtester(dm)
llm = LLMClient(config.llm)
realizer = FactorRealizer(llm, max_ast_depth=12)
mutator = MutationOperator(llm)
crossover_op = CrossoverOperator(llm)

# ═══ Stage 2: 生成假设 ═══
logger.info("")
logger.info("=" * 60)
logger.info("Stage 2: 生成多样化假设")
logger.info("=" * 60)

planner = DiversifiedPlanner(llm)
hypotheses = planner.generate_hypotheses(
    "A股量价因子挖掘：动量、反转、波动率、流动性、微观结构、换手率异常、量价背离、日内模式等多维度alpha因子",
    n=NUM_HYPOTHESES
)

with open(f'{config.output_dir}/hypotheses.json', 'w') as f:
    json.dump(hypotheses, f, indent=2, ensure_ascii=False)

for h in hypotheses:
    logger.info(f"  [{h['id']}] {h['name']} ({h.get('category','?')})")

# ═══ Stage 3: 因子实现 ═══
logger.info("")
logger.info("=" * 60)
logger.info("Stage 3: 因子实现 (假设→代码)")
logger.info("=" * 60)

trajectories = []
traj_counter = 0

for h in hypotheses:
    traj_counter += 1
    tid = f'T{traj_counter:04d}'
    logger.info(f"  实现 {h['id']}: {h['name']}")
    try:
        result = realizer.realize(h)
    except Exception as e:
        logger.warning(f"    ✗ 失败: {e}")
        continue
    if result is None:
        logger.warning(f"    ✗ 代码生成失败")
        continue

    metrics = bt.full_evaluate(result['code'])
    if metrics is None:
        logger.warning(f"    ✗ 回测失败")
        continue

    train_m = metrics['train']
    rewards = compute_step_rewards(train_m)
    traj = Trajectory(
        id=tid, generation=0, origin='original',
        hypothesis=result['hypothesis'], expression=result['expression'],
        rationale=result['rationale'], code=result['code'],
        ast_depth=result['ast_depth'],
        train_metrics=train_m, test_metrics=metrics.get('test', {}),
        step_rewards=rewards, is_valid=True,
    )
    trajectories.append(traj)
    test_m = metrics.get('test', {})
    logger.info(f"    ✓ IC={train_m['ic_mean']:.4f} Sharpe={train_m['sharpe']:.2f} "
                f"(test IC={test_m.get('ic_mean', 0):.4f}) Score={traj.overall_score:.2f}")

logger.info(f"\n初始轨迹: {len(trajectories)}/{len(hypotheses)} 成功")
all_trajectories = list(trajectories)

# ═══ Stage 4: 进化 ═══
logger.info("")
logger.info("=" * 60)
logger.info(f"Stage 4: 轨迹进化 ({NUM_GENERATIONS} 代)")
logger.info("=" * 60)

for gen in range(1, NUM_GENERATIONS + 1):
    gen_start = time.time()
    logger.info(f"\n{'─'*50}")
    logger.info(f"Generation {gen}/{NUM_GENERATIONS}")
    logger.info(f"{'─'*50}")

    new_trajs = []
    valid = [t for t in trajectories if t.is_valid]
    if not valid:
        logger.warning("没有有效轨迹，跳过本代")
        continue

    # ── 变异 ──
    valid.sort(key=lambda t: t.overall_score, reverse=True)
    mutation_targets = valid[:MUTATION_PER_GEN]

    for parent in mutation_targets:
        logger.info(f"  [Mut] {parent.id} ({parent.weakest_step}, score={parent.overall_score:.2f})")
        try:
            child = mutator.mutate(parent, gen)
        except Exception as e:
            logger.warning(f"    ✗ Mutation error: {str(e)[:80]}")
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

        train_m = metrics['train']
        child.train_metrics = train_m
        child.test_metrics = metrics.get('test', {})
        child.step_rewards = compute_step_rewards(train_m)
        child.is_valid = True
        new_trajs.append(child)
        all_trajectories.append(child)
        logger.info(f"    ✓ {child.id} IC={train_m['ic_mean']:.4f} Sharpe={train_m['sharpe']:.2f} Score={child.overall_score:.2f}")

    # ── 交叉 ──
    valid_for_cross = [t for t in trajectories + new_trajs if t.is_valid]
    if len(valid_for_cross) >= 2:
        pairs = crossover_op.select_parents(valid_for_cross, CROSSOVER_PER_GEN)
        for pa, pb in pairs:
            logger.info(f"  [Cross] {pa.id} × {pb.id}")
            try:
                child = crossover_op.crossover(pa, pb, gen)
            except Exception as e:
                logger.warning(f"    ✗ Crossover error: {str(e)[:80]}")
                continue
            if child is None or not child.code:
                continue

            traj_counter += 1
            child.id = f'T{traj_counter:04d}'
            metrics = bt.full_evaluate(child.code)
            if metrics is None:
                continue

            train_m = metrics['train']
            child.train_metrics = train_m
            child.test_metrics = metrics.get('test', {})
            child.step_rewards = compute_step_rewards(train_m)
            child.is_valid = True
            new_trajs.append(child)
            all_trajectories.append(child)
            logger.info(f"    ✓ {child.id} IC={train_m['ic_mean']:.4f} Sharpe={train_m['sharpe']:.2f} Score={child.overall_score:.2f}")

    # ── 更新种群 ──
    trajectories = trajectories + new_trajs
    # 保留 top 20 + elites
    valid_all = [t for t in trajectories if t.is_valid]
    valid_all.sort(key=lambda t: t.overall_score, reverse=True)
    trajectories = valid_all[:20]

    gen_time = time.time() - gen_start
    best = trajectories[0] if trajectories else None
    logger.info(f"\n  Gen {gen} 完成: +{len(new_trajs)}个, 种群={len(trajectories)}, "
                f"耗时={gen_time/60:.1f}min")
    if best:
        logger.info(f"  最佳: {best.id} Score={best.overall_score:.2f} "
                    f"IC={best.train_metrics.get('ic_mean',0):.4f} "
                    f"Sharpe={best.train_metrics.get('sharpe',0):.2f}")

    # Checkpoint
    with open(f'{config.output_dir}/checkpoint_gen{gen:02d}.json', 'w') as f:
        json.dump({
            'generation': gen,
            'population': [t.to_dict() for t in trajectories],
            'total_trajectories': len(all_trajectories),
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
logger.info(f"质量分级: {summary.get('tiers', {})}")
if summary['total'] > 0:
    logger.info(f"平均IC: {summary.get('avg_ic', 0):.4f}, 最佳IC: {summary.get('best_ic', 0):.4f}")

pool_path = pool.export()

with open(f'{config.output_dir}/all_trajectories.json', 'w') as f:
    json.dump([t.to_dict() for t in all_trajectories], f, indent=2, ensure_ascii=False, default=str)

# ═══ 最终报告 ═══
elapsed = time.time() - start_time
valid_final = [t for t in all_trajectories if t.is_valid]
valid_final.sort(key=lambda t: t.overall_score, reverse=True)

logger.info("")
logger.info("=" * 60)
logger.info("最终报告")
logger.info("=" * 60)
logger.info(f"总耗时: {elapsed/60:.1f} 分钟")
logger.info(f"有效因子: {len(valid_final)} / {len(all_trajectories)}")
logger.info(f"因子池: {summary['total']}个")
logger.info(f"")

logger.info(f"{'Rank':>4} {'ID':<8} {'来源':<10} {'IC':>8} {'RankIC':>8} {'Sharpe':>8} "
            f"{'年化':>8} {'MDD':>8} {'总分':>8}")
for i, t in enumerate(valid_final[:20], 1):
    m = t.train_metrics
    logger.info(f"{i:>4} {t.id:<8} {t.origin:<10} {m.get('ic_mean',0):>8.4f} "
                f"{m.get('rank_ic_mean',0):>8.4f} {m.get('sharpe',0):>8.2f} "
                f"{m.get('annual_return',0):>8.2%} {m.get('max_drawdown',0):>8.2%} "
                f"{t.overall_score:>8.2f}")

if valid_final:
    best = valid_final[0]
    test_m = best.test_metrics
    logger.info(f"\n最佳因子: {best.id} ({best.origin})")
    if best.hypothesis:
        logger.info(f"假设: {best.hypothesis.get('name','')}")
        logger.info(f"  {best.hypothesis.get('description','')[:150]}")
    logger.info(f"表达式: {best.expression}")
    logger.info(f"训练: IC={best.train_metrics.get('ic_mean',0):.4f} Sharpe={best.train_metrics.get('sharpe',0):.2f} "
                f"年化={best.train_metrics.get('annual_return',0):.2%} MDD={best.train_metrics.get('max_drawdown',0):.2%}")
    if test_m:
        logger.info(f"测试: IC={test_m.get('ic_mean',0):.4f} Sharpe={test_m.get('sharpe',0):.2f} "
                    f"年化={test_m.get('annual_return',0):.2%} MDD={test_m.get('max_drawdown',0):.2%}")

logger.info(f"\n因子池: {pool_path}")
logger.info("=" * 60)
