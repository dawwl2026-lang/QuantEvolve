"""
Walk-Forward V4: 滚动窗口 + 基本面增强

设计思路:
  V3 walk-forward 已证明滚动窗口能解决 OOS 衰减.
  V4 在 V3 基础上加入基本面字段 (PE/PB/MV), 看是否进一步提升 OOS.

窗口配置 (与 V3 完全一致, 便于对比):
  - 训练: 24 个月
  - 预测: 6 个月
  - 步进: 6 个月
  - ~8 个窗口 (2022-01 → 2025-12)
  - 每窗口: 5 假设, 2 代进化 (减少 LLM 调用)
"""
import argparse
import json
import os
import sys
import time

for v in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"]:
    os.environ.pop(v, None)

import numpy as np
import pandas as pd
from loguru import logger

from quantevolve.config import Config
from quantevolve.data.data_manager import DataManager
from quantevolve.evaluation.metrics import set_ann_factor
from quantevolve.llm.client import LLMClient
from quantevolve.walkforward import WalkForwardEngine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None, help="输出目录 (默认自动)")
    parser.add_argument("--index", default="000300",
                        help="指数代码: 000300/000905/000852")
    parser.add_argument("--no-fundamental", action="store_true",
                        help="禁用基本面 (与 V3 等价)")
    parser.add_argument("--small", action="store_true",
                        help="缩减规模 (4 假设 × 2 代, 更快)")
    args = parser.parse_args()

    if args.output is None:
        idx_name = {"000300": "csi300", "000905": "csi500", "000852": "csi1000"}
        args.output = f"output_wf_v4_{idx_name.get(args.index, args.index)}"

    config = Config()
    config.data.index_code = args.index
    config.data.start_date = "2020-01-01"
    config.data.end_date = "2025-12-31"
    config.data.enable_extended_fields = not args.no_fundamental
    config.llm.timeout = 300

    OUTPUT_DIR = args.output
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.remove()
    logger.add(sys.stderr, level="INFO",
               format="{time:HH:mm:ss} | {level:<7} | {message}")
    logger.add(f"{OUTPUT_DIR}/walkforward_v4.log",
               level="DEBUG", rotation="50 MB")

    set_ann_factor(252)

    # ═══ 加载数据 ═══
    logger.info("=" * 60)
    logger.info(f"V4 Walk-Forward (基本面={'启用' if config.data.enable_extended_fields else '禁用'})")
    logger.info("=" * 60)

    dm = DataManager(config.data)
    dm.load_universe()
    close = dm.get_panel("close")
    logger.info(f"价量数据: {close.shape[0]}日 × {close.shape[1]}股 "
                f"({close.index[0].date()} → {close.index[-1].date()})")

    if config.data.enable_extended_fields:
        logger.info("加载基本面字段 (cache hit, 应该瞬时完成)...")
        dm.load_universe_extended()
        pe_panel = dm.get_extended_panel("pe_ttm")
        if not pe_panel.empty:
            logger.info(f"基本面数据: {pe_panel.shape[0]}日 × {pe_panel.shape[1]}股")
        else:
            logger.warning("基本面面板为空, 回退到纯量价")
            config.data.enable_extended_fields = False

    llm = LLMClient(config.llm)

    # ═══ Walk-Forward 引擎 ═══
    if args.small:
        n_hyp, n_gen, n_mut, n_cross = 4, 2, 3, 1
    else:
        n_hyp, n_gen, n_mut, n_cross = 5, 2, 4, 2

    engine = WalkForwardEngine(
        dm=dm,
        llm=llm,
        config=config,
        train_months=24,
        test_months=6,
        step_months=6,
        n_hypotheses=n_hyp,
        n_generations=n_gen,
        mutations_per_gen=n_mut,
        crossovers_per_gen=n_cross,
        output_dir=OUTPUT_DIR,
        enable_fundamental=config.data.enable_extended_fields,
    )

    windows = engine.build_windows()
    logger.info(f"\n滚动窗口: {len(windows)} 个")
    for w in windows:
        logger.info(f"  W{w.window_id}: Train {w.train_start.date()}→{w.train_end.date()} | "
                    f"Test {w.test_start.date()}→{w.test_end.date()}")

    # 估算 LLM 调用数
    calls_per_window = n_hyp + n_gen * (n_mut * 2 + n_cross)  # mut may need re-realize
    total_calls = len(windows) * calls_per_window
    logger.info(f"\n预估 LLM 调用: ~{total_calls} 次 "
                f"(每窗口 ~{calls_per_window} 次)")
    logger.info(f"按 1 min/call 估算: {total_calls/60:.1f} 小时\n")

    direction = (
        "A股沪深300多维度alpha因子. 覆盖: 动量/反转、波动率、流动性/换手率、"
        "量价关系、微观结构(缺口/影线)、截面相对强度. 注意A股T+1、涨跌停板特性."
    )
    if config.data.enable_extended_fields:
        direction += (
            " 强烈建议生成 1-2 个基本面复合假设: "
            "估值反转 (低PE/低PB)、规模因子 (log_mv)、估值×动量复合, "
            "请利用 pe_ttm/pb/total_mv 等基本面字段."
        )

    start_time = time.time()
    result = engine.run(direction)
    elapsed = time.time() - start_time

    # ═══ 报告 ═══
    logger.info("")
    logger.info("=" * 70)
    logger.info(f"V4 Walk-Forward 最终报告 "
                f"(基本面={'启用' if config.data.enable_extended_fields else '禁用'})")
    logger.info("=" * 70)
    logger.info(f"总耗时: {elapsed/60:.1f} 分钟")
    logger.info(f"窗口数: {len(windows)}")
    logger.info(f"因子库累计: {result['factor_library_size']} 个")

    logger.info(f"\n{'W':>3} {'训练期':^23} {'测试期':^23} {'因子':>5} {'选中':>4} "
                f"{'Train IC':>9} {'Test IC':>8} {'Sharpe':>8} {'Return':>9}")
    logger.info(f"{'─' * 105}")

    for wd in result["windows"]:
        logger.info(
            f"W{wd['window_id']:>2} {str(wd['train_start'])[:10]}→{str(wd['train_end'])[:10]} "
            f"{str(wd['test_start'])[:10]}→{str(wd['test_end'])[:10]} "
            f"{wd['n_factors']:>5} {wd['n_selected']:>4} "
            f"{wd['train_ic']:>9.4f} {wd['test_ic']:>8.4f} "
            f"{wd['test_sharpe']:>8.2f} {wd['test_return']:>8.2%}"
        )

    oos = result.get("oos_metrics", {})
    if oos:
        logger.info(f"\n拼接OOS表现 ({oos.get('n_days', 0)} 个交易日):")
        logger.info(f"  平均IC:    {oos.get('ic_mean', 0):.4f}")
        logger.info(f"  Sharpe:    {oos.get('sharpe', 0):.2f}")
        logger.info(f"  年化收益:   {oos.get('annual_return', 0):.2%}")
        logger.info(f"  最大回撤:   {oos.get('max_drawdown', 0):.2%}")
        logger.info(f"  Calmar:    {oos.get('calmar', 0):.2f}")
        logger.info(f"  累计收益:   {oos.get('total_return', 0):.2%}")

    # Explicit factor library export (belt-and-suspenders with engine.run())
    lib_path = os.path.join(OUTPUT_DIR, "factor_library.json")
    if not os.path.exists(lib_path) and hasattr(engine, "_factor_library") and engine._factor_library:
        import json as _json
        lib_data = [
            {"id": fid, "code": fi["code"], "expression": fi.get("expression", ""),
             "hypothesis": fi.get("hypothesis", {}), "train_ic": fi.get("ic", 0)}
            for fid, fi in engine._factor_library.items()
        ]
        with open(lib_path, "w") as f:
            _json.dump(lib_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Factor library exported: {len(lib_data)} factors → {lib_path}")

    logger.info(f"\n结果已保存: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
