"""
V4: 引入基本面因子 (估值 + 市值)
基于 V2 (Purged CV + 因子组合) 扩展:
  - 开启 AkShare 抓取 PE/PB/PS/总市值/流通市值
  - 规划器强制生成估值/规模/质量类假设
  - 因子实现支持自适应签名 (兼容旧量价因子)
  - 新类别与量价因子共同进化+组合

运行:
    python3 run_v4.py                # 默认沪深300, 20假设×20代
    python3 run_v4.py --small        # 小规模烟测 (6假设×3代)
"""
import argparse
import json
import os
import sys
import time

for v in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"]:
    os.environ.pop(v, None)

from loguru import logger
import numpy as np

from quantevolve.config import Config
from quantevolve.data.data_manager import DataManager
from quantevolve.evaluation.backtester import Backtester
from quantevolve.evaluation.metrics import set_ann_factor, compute_step_rewards
from quantevolve.evolution.crossover import CrossoverOperator
from quantevolve.evolution.mutation import MutationOperator
from quantevolve.evolution.trajectory import Trajectory
from quantevolve.llm.client import LLMClient
from quantevolve.planning.diversified_planner import DiversifiedPlanner
from quantevolve.pool.combiner import FactorCombiner
from quantevolve.pool.factor_pool import FactorPool
from quantevolve.realization.factor_realizer import FactorRealizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", action="store_true", help="小规模烟测 (6×3)")
    parser.add_argument("--medium", action="store_true",
                        help="中等规模 (15×10), 与 V2 量级相当但更快")
    parser.add_argument("--output", default="output_v4", help="输出目录")
    parser.add_argument("--index", default="000300", help="指数代码")
    parser.add_argument("--no-fundamental", action="store_true",
                        help="禁用基本面字段 (对照组)")
    args = parser.parse_args()

    # ═══ 配置 ═══
    config = Config()
    config.data.index_code = args.index
    config.data.start_date = "2020-01-01"
    config.data.end_date = "2025-12-31"
    config.data.enable_extended_fields = not args.no_fundamental
    config.output_dir = args.output
    config.llm.timeout = 300
    config.evolution.max_ast_depth = 12
    config.evolution.min_ic = 0.003
    config.evolution.min_sharpe = -999
    os.makedirs(config.output_dir, exist_ok=True)

    logger.remove()
    logger.add(sys.stderr, level="INFO",
               format="{time:HH:mm:ss} | {level:<7} | {message}")
    logger.add(f"{config.output_dir}/quantevolve.log",
               level="DEBUG", rotation="50 MB")

    set_ann_factor(252)

    if args.small:
        NUM_HYPOTHESES = 6
        NUM_GENERATIONS = 3
        MUTATION_PER_GEN = 3
        CROSSOVER_PER_GEN = 2
    elif args.medium:
        NUM_HYPOTHESES = 15
        NUM_GENERATIONS = 10
        MUTATION_PER_GEN = 6
        CROSSOVER_PER_GEN = 3
    else:
        NUM_HYPOTHESES = 20
        NUM_GENERATIONS = 20
        MUTATION_PER_GEN = 10
        CROSSOVER_PER_GEN = 5

    start_time = time.time()

    # ═══ Stage 1: 加载数据 ═══
    logger.info("=" * 60)
    logger.info(f"V4 Stage 1: 加载数据 (index={args.index}, "
                f"fundamental={config.data.enable_extended_fields})")
    logger.info("=" * 60)

    dm = DataManager(config.data)
    dm.load_universe()
    close = dm.get_panel("close")
    logger.info(f"量价数据: {close.shape[0]}日 × {close.shape[1]}股")

    if config.data.enable_extended_fields:
        logger.info("加载基本面扩展字段 (AkShare, 首次较慢)...")
        dm.load_universe_extended()
        pe_panel = dm.get_extended_panel("pe_ttm")
        if not pe_panel.empty:
            logger.info(f"基本面数据: {pe_panel.shape[0]}日 × {pe_panel.shape[1]}股")
        else:
            logger.warning("基本面面板为空, 将回退到纯量价模式")
            config.data.enable_extended_fields = False

    train_end = dm.train_test_split()
    logger.info(f"训练: → {train_end.date()} | 测试: {train_end.date()} →")

    bt = Backtester(dm, n_folds=5, purge_days=20)
    llm = LLMClient(config.llm)
    realizer = FactorRealizer(llm, max_ast_depth=12)
    mutator = MutationOperator(llm)
    crossover_op = CrossoverOperator(llm)

    # ═══ Stage 2: 多样化假设 ═══
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"V4 Stage 2: 生成多样化假设 ({NUM_HYPOTHESES}个)")
    logger.info("=" * 60)

    planner = DiversifiedPlanner(
        llm, enable_fundamental=config.data.enable_extended_fields
    )

    direction = (
        "A股沪深300多维度alpha因子挖掘。必须覆盖以下全部类别:\n"
        "1. 动量/趋势因子 (价格动量、收益率持续性)\n"
        "2. 反转/均值回归因子 (超跌反弹、过热回调)\n"
        "3. 波动率因子 (日内振幅、波动率变化)\n"
        "4. 流动性/换手率因子 (换手率异常、流动性冲击)\n"
        "5. 量价关系因子 (量价背离、量能确认)\n"
        "6. 微观结构因子 (隔夜缺口、日内模式、上下影线)\n"
        "7. 截面相对强度因子 (行业中性动量、相对强弱)\n"
    )
    if config.data.enable_extended_fields:
        direction += (
            "8. 估值因子 (低PE/低PB反转、EP/BP截面排序)\n"
            "9. 规模因子 (小盘股效应、log_mv截面排序)\n"
            "10. 质量/复合因子 (估值+动量复合, 低估值+趋势确认)\n"
        )
    direction += "每个类别至少生成 2-3 个假设。"

    hypotheses = planner.generate_hypotheses(direction, n=NUM_HYPOTHESES)

    with open(f"{config.output_dir}/hypotheses.json", "w") as f:
        json.dump(hypotheses, f, indent=2, ensure_ascii=False)

    cats = {}
    for h in hypotheses:
        c = h.get("category", "unknown")
        cats[c] = cats.get(c, 0) + 1
    logger.info(f"假设类别分布: {cats}")

    # ═══ Stage 3: 因子实现 ═══
    logger.info("")
    logger.info("=" * 60)
    logger.info("V4 Stage 3: 因子实现")
    logger.info("=" * 60)

    trajectories = []
    traj_counter = 0

    for h in hypotheses:
        traj_counter += 1
        tid = f"T{traj_counter:04d}"
        logger.info(f"  实现 {h['id']}: {h['name']} ({h.get('category','')})")
        try:
            result = realizer.realize(h)
        except Exception as e:
            logger.warning(f"    x 失败: {str(e)[:60]}")
            continue
        if result is None:
            logger.warning(f"    x 代码生成失败")
            continue

        metrics = bt.full_evaluate(result["code"])
        if metrics is None:
            logger.warning(f"    x 回测失败")
            continue

        cv_m = metrics["cv"]
        train_m = metrics["train"]
        test_m = metrics["test"]
        rewards = compute_step_rewards(cv_m)

        traj = Trajectory(
            id=tid, generation=0, origin="original",
            hypothesis=result["hypothesis"],
            expression=result["expression"],
            rationale=result["rationale"],
            code=result["code"],
            ast_depth=result["ast_depth"],
            train_metrics=cv_m,
            test_metrics=test_m,
            step_rewards=rewards, is_valid=True,
        )
        trajectories.append(traj)

        logger.info(f"    OK CV_IC={cv_m['ic_mean']:.4f} "
                    f"Sharpe={cv_m['sharpe']:.2f} Score={traj.overall_score:.2f}")

    logger.info(f"\n初始轨迹: {len(trajectories)}/{len(hypotheses)} 成功")
    all_trajectories = list(trajectories)

    # ═══ Stage 4: 进化 ═══
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"V4 Stage 4: 轨迹进化 ({NUM_GENERATIONS}代)")
    logger.info("=" * 60)

    for gen in range(1, NUM_GENERATIONS + 1):
        gen_start = time.time()
        logger.info(f"\n{'─'*50}")
        logger.info(f"Generation {gen}/{NUM_GENERATIONS}")

        new_trajs = []
        valid = [t for t in trajectories if t.is_valid]
        if not valid:
            logger.warning("无有效轨迹")
            continue

        valid.sort(key=lambda t: t.overall_score, reverse=True)

        # 变异
        for parent in valid[:MUTATION_PER_GEN]:
            try:
                child = mutator.mutate(parent, gen)
            except Exception as e:
                logger.debug(f"Mut fail: {e}")
                continue
            if child is None:
                continue

            traj_counter += 1
            child.id = f"T{traj_counter:04d}"

            if not child.code and child.hypothesis:
                try:
                    r = realizer.realize(child.hypothesis)
                    if r:
                        child.expression = r["expression"]
                        child.code = r["code"]
                        child.ast_depth = r["ast_depth"]
                except Exception:
                    pass

            if not child.code:
                continue

            metrics = bt.full_evaluate(child.code)
            if metrics is None:
                continue

            cv_m = metrics["cv"]
            child.train_metrics = cv_m
            child.test_metrics = metrics.get("test", {})
            child.step_rewards = compute_step_rewards(cv_m)
            child.is_valid = True
            new_trajs.append(child)
            all_trajectories.append(child)
            logger.info(f"    + {child.id}[mut] CV_IC={cv_m['ic_mean']:.4f} "
                        f"Score={child.overall_score:.2f}")

        # 交叉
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
                child.id = f"T{traj_counter:04d}"
                metrics = bt.full_evaluate(child.code)
                if metrics is None:
                    continue

                cv_m = metrics["cv"]
                child.train_metrics = cv_m
                child.test_metrics = metrics.get("test", {})
                child.step_rewards = compute_step_rewards(cv_m)
                child.is_valid = True
                new_trajs.append(child)
                all_trajectories.append(child)
                logger.info(f"    + {child.id}[cross] CV_IC={cv_m['ic_mean']:.4f} "
                            f"Score={child.overall_score:.2f}")

        # 选择
        trajectories = trajectories + new_trajs
        valid_all = [t for t in trajectories if t.is_valid]
        valid_all.sort(key=lambda t: t.overall_score, reverse=True)
        trajectories = valid_all[:30]

        gen_time = time.time() - gen_start
        best = trajectories[0] if trajectories else None
        logger.info(f"  Gen {gen}: +{len(new_trajs)}个, "
                    f"种群={len(trajectories)}, {gen_time/60:.1f}min")
        if best:
            logger.info(f"  最佳: {best.id} Score={best.overall_score:.2f} "
                        f"CV_IC={best.train_metrics.get('ic_mean',0):.4f}")

        # Incremental persistence: save all trajectories every generation
        # so we can recover from interruptions without losing work
        try:
            with open(f"{config.output_dir}/all_trajectories.json", "w") as f:
                json.dump([t.to_dict() for t in all_trajectories],
                          f, indent=2, ensure_ascii=False, default=str)
        except Exception as e:
            logger.warning(f"Incremental save failed: {e}")

        if gen % 5 == 0:
            with open(f"{config.output_dir}/checkpoint_gen{gen:02d}.json", "w") as f:
                json.dump({
                    "generation": gen,
                    "total_trajectories": len(all_trajectories),
                    "population_size": len(trajectories),
                }, f, indent=2, default=str)

    # ═══ Stage 5: 因子池 ═══
    logger.info("")
    logger.info("=" * 60)
    logger.info("V4 Stage 5: 因子池聚合")
    logger.info("=" * 60)

    pool = FactorPool(config.evolution, config.output_dir)
    for t in all_trajectories:
        pool.add_from_trajectory(t, t.generation)

    summary = pool.get_summary()
    logger.info(f"因子池: {summary['total']}个, 分级: {summary.get('tiers', {})}")
    pool.export()

    # ═══ 类别分解 ═══
    logger.info("")
    logger.info("=" * 60)
    logger.info("V4 类别分解 (基本面 vs 量价)")
    logger.info("=" * 60)

    by_cat = {}
    for t in all_trajectories:
        if not t.is_valid:
            continue
        cat = t.hypothesis.get("category", "unknown")
        by_cat.setdefault(cat, []).append(t)

    logger.info(f"{'类别':<20} {'因子数':>6} {'平均CV_IC':>12} {'最佳CV_IC':>12}")
    for cat, trajs in sorted(by_cat.items()):
        ics = [t.train_metrics.get("ic_mean", 0) for t in trajs]
        logger.info(f"{cat:<20} {len(trajs):>6} "
                    f"{np.mean(ics):>12.4f} {max(ics):>12.4f}")

    # ═══ 因子组合 ═══
    logger.info("")
    logger.info("=" * 60)
    logger.info("V4 Stage 6: 因子组合")
    logger.info("=" * 60)

    returns_panel = dm.get_returns(period=1)
    combiner = FactorCombiner(returns_panel, train_end)

    factor_values = {}
    pool_factors = json.loads(
        open(f"{config.output_dir}/factor_pool.json").read()
    )["factors"]
    for finfo in pool_factors:
        fid = finfo["trajectory_id"]
        fv = bt.execute_factor(finfo["code"])
        if fv is not None:
            factor_values[fid] = fv
    logger.info(f"有效因子: {len(factor_values)}个")

    combination_results = {}

    for name, func in [
        ("ic_weighted", lambda: combiner.ic_weighted_combine(factor_values)),
        ("greedy", lambda: combiner.greedy_forward_select(factor_values, max_factors=30)),
        ("ridge", lambda: combiner.ridge_combine(factor_values, alpha=1.0)),
    ]:
        logger.info(f"\n--- {name} ---")
        try:
            comp, _ = func()
            if comp is not None and not comp.empty:
                ev = combiner.evaluate_composite(comp)
                combination_results[name] = ev
                logger.info(f"  Train: IC={ev['train'].get('ic_mean',0):.4f} "
                            f"Sharpe={ev['train'].get('sharpe',0):.2f}")
                logger.info(f"  Test:  IC={ev['test'].get('ic_mean',0):.4f} "
                            f"Sharpe={ev['test'].get('sharpe',0):.2f}")
        except Exception as e:
            logger.warning(f"  {name} failed: {e}")

    # ═══ 最终报告 ═══
    elapsed = time.time() - start_time
    logger.info("")
    logger.info("=" * 70)
    logger.info("V4 最终报告")
    logger.info("=" * 70)
    logger.info(f"耗时: {elapsed/60:.1f} 分钟")
    logger.info(f"因子: {len(all_trajectories)} 轨迹, {summary['total']} 入池")
    logger.info(f"基本面字段: "
                f"{'启用' if config.data.enable_extended_fields else '禁用'}")

    # 保存
    with open(f"{config.output_dir}/all_trajectories.json", "w") as f:
        json.dump([t.to_dict() for t in all_trajectories],
                  f, indent=2, ensure_ascii=False, default=str)

    def convert(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    with open(f"{config.output_dir}/combination_results.json", "w") as f:
        json.dump(combination_results, f, indent=2, default=convert)

    logger.info(f"\n结果已保存到 {config.output_dir}/")


if __name__ == "__main__":
    main()
