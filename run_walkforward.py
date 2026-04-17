"""
Walk-Forward 滚动进化运行脚本

窗口设计:
  - 训练: 24个月 (2年历史)
  - 预测: 3个月 (季度前瞻)
  - 步进: 3个月 (无重叠)
  - 每窗口: 10假设, 8代进化, 因子库carry-forward

预计产生 ~14 个窗口覆盖 2022-01 → 2025-12
"""
import sys, os, json, time

for v in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(v, None)

from loguru import logger
from quantevolve.config import Config
from quantevolve.data.data_manager import DataManager
from quantevolve.evaluation.metrics import set_ann_factor
from quantevolve.llm.client import LLMClient
from quantevolve.walkforward import WalkForwardEngine

import numpy as np
import pandas as pd

# ═══ 配置 ═══
config = Config()
config.data.start_date = '2020-01-01'
config.data.end_date = '2025-12-31'
config.llm.timeout = 300
OUTPUT_DIR = 'output_wf'
os.makedirs(OUTPUT_DIR, exist_ok=True)

logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level:<7} | {message}")
logger.add(f"{OUTPUT_DIR}/walkforward.log", level="DEBUG", rotation="50 MB")

set_ann_factor(252)

# ═══ 加载数据 ═══
logger.info("加载数据...")
dm = DataManager(config.data)
dm.load_universe()
close = dm.get_panel('close')
logger.info(f"数据: {close.shape[0]}日 × {close.shape[1]}股 ({close.index[0].date()} → {close.index[-1].date()})")

llm = LLMClient(config.llm)

# ═══ Walk-Forward ═══
engine = WalkForwardEngine(
    dm=dm,
    llm=llm,
    config=config,
    train_months=24,     # 2年训练
    test_months=6,       # 6个月预测
    step_months=6,       # 6个月步进 → ~8个窗口
    n_hypotheses=6,      # 每窗口6个假设 (因子库carry-forward补充)
    n_generations=3,     # 3代进化 (前3代贡献最大)
    mutations_per_gen=5,
    crossovers_per_gen=2,
    output_dir=OUTPUT_DIR,
)

windows = engine.build_windows()
logger.info(f"滚动窗口数: {len(windows)}")
for w in windows:
    logger.info(f"  W{w.window_id}: Train {w.train_start.date()}→{w.train_end.date()} | "
                f"Test {w.test_start.date()}→{w.test_end.date()}")

direction = (
    "A股沪深300多维度alpha因子。覆盖：动量/反转、波动率、流动性/换手率、"
    "量价关系、微观结构(缺口/影线)、截面相对强度。注意A股T+1、涨跌停板特性。"
)

start_time = time.time()
result = engine.run(direction)
elapsed = time.time() - start_time

# ═══ 报告 ═══
logger.info("")
logger.info("=" * 70)
logger.info("Walk-Forward 最终报告")
logger.info("=" * 70)
logger.info(f"总耗时: {elapsed/60:.1f} 分钟")
logger.info(f"窗口数: {len(windows)}")
logger.info(f"因子库累计: {result['factor_library_size']} 个")

# 每窗口表现
logger.info(f"\n{'W':>3} {'训练期':^23} {'测试期':^23} {'因子':>5} {'选中':>4} {'Train IC':>9} {'Test IC':>8} {'Test Sharpe':>11} {'Test Ret':>9}")
logger.info(f"{'─'*105}")

for wd in result['windows']:
    logger.info(f"W{wd['window_id']:>2} {str(wd['train_start'])[:10]}→{str(wd['train_end'])[:10]} "
                f"{str(wd['test_start'])[:10]}→{str(wd['test_end'])[:10]} "
                f"{wd['n_factors']:>5} {wd['n_selected']:>4} "
                f"{wd['train_ic']:>9.4f} {wd['test_ic']:>8.4f} "
                f"{wd['test_sharpe']:>11.2f} {wd['test_return']:>8.2%}")

# 拼接OOS指标
oos = result.get('oos_metrics', {})
if oos:
    logger.info(f"\n拼接OOS表现 ({oos.get('n_days', 0)}个交易日):")
    logger.info(f"  平均IC:    {oos.get('ic_mean', 0):.4f}")
    logger.info(f"  Sharpe:    {oos.get('sharpe', 0):.2f}")
    logger.info(f"  年化收益:   {oos.get('annual_return', 0):.2%}")
    logger.info(f"  最大回撤:   {oos.get('max_drawdown', 0):.2%}")
    logger.info(f"  Calmar:    {oos.get('calmar', 0):.2f}")
    logger.info(f"  累计收益:   {oos.get('total_return', 0):.2%}")

    logger.info(f"\n与论文对比:")
    logger.info(f"  {'指标':<14} {'论文':>10} {'WF OOS':>10}")
    logger.info(f"  {'IC':<14} {'0.1501':>10} {oos.get('ic_mean',0):>10.4f}")
    logger.info(f"  {'年化超额':<14} {'27.75%':>10} {oos.get('annual_return',0):>9.2%}")
    logger.info(f"  {'MDD':<14} {'-7.98%':>10} {oos.get('max_drawdown',0):>9.2%}")
    logger.info(f"  {'Calmar':<14} {'3.48':>10} {oos.get('calmar',0):>10.2f}")

logger.info(f"\n结果已保存: {OUTPUT_DIR}/")
logger.info("=" * 70)
