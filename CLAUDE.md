# QuantEvolve - A股 Alpha因子进化挖掘框架

## Project Overview
QuantEvolve 复现 QuantaAlpha 论文 (arXiv 2602.07085) 的4阶段进化因子挖掘方法。
通过 LLM 驱动的轨迹级进化，自动挖掘、进化和验证A股 alpha 因子。

## Architecture (4-Stage Pipeline)
- **Stage 1 - Diversified Planning**: 多样化规划，生成语义差异化的因子假设
- **Stage 2 - Factor Realization**: 因子实现，假设→算子AST→可执行代码
- **Stage 3 - Trajectory Evolution**: 轨迹进化，变异(定向修正最弱步骤)+交叉(重组优势段)
- **Stage 4 - Factor Pool Aggregation**: 因子池聚合，S/A/B/C质量分级+AST去重

## Tech Stack
- Python 3.9+
- BaoStock (A股数据，免费无需API key，TCP直连不受代理影响)
- Claude CLI (LLM调用，Max Pro订阅，无需API key)
- Pandas/NumPy (回测&评估)

## Key Commands
```bash
# 安装依赖
pip install -r requirements.txt

# 运行因子挖掘（默认沪深300）
python3 -m quantevolve

# 自定义研究方向
python3 -m quantevolve -d "A股量价因子" --index 000300 -g 15 -v

# 使用中证500
python3 -m quantevolve --index 000905

# 查看结果
python3 -m quantevolve.dashboard

# V4 基本面增强 (PE/PB/MV)
python3 run_v4.py --small               # 烟测 (6×3, ~20min)
python3 run_v4.py --medium              # 中等 (15×10, ~3h)
python3 run_v4.py                       # 完整 (20×20)

# V4 Walk-Forward (最佳方案, 年化32.9%)
python3 run_walkforward_v4.py --small   # 快速 (4假设×2代/窗口, ~3h)
python3 run_walkforward_v4.py           # 标准 (5×2/窗口)

# 数据交叉验证 (BaoStock vs AkShare)
python3 cross_validate.py --n 20
python3 cross_validate.py --tushare     # 启用三源仲裁 (需TUSHARE_TOKEN)
```

## Data
- **主力源**: BaoStock TCP 直连，无需代理、无需API key
- **扩展源**: AkShare (东方财富/网易) — PE/PB/PS/市值/北向资金/融资融券
- **仲裁源**: Tushare Pro (可选, 需 token)
- 自动获取指数成分股（沪深300/中证500）
- 前复权日频 OHLCV + 成交额 + 换手率 + 基本面
- Parquet 本地缓存

## Module Map
```
quantevolve/
├── config.py                     # 全局配置 (含 enable_extended_fields)
├── mine.py                       # 主管线编排
├── walkforward.py                # Walk-Forward 滚动进化引擎 (V3/V4)
├── dashboard.py                  # 结果查看器
├── data/
│   ├── ashare_client.py          # BaoStock 数据客户端 (主力源)
│   ├── akshare_client.py         # AkShare 客户端 (扩展源+交叉验证)
│   ├── tushare_client.py         # Tushare Pro 客户端 (仲裁源)
│   └── data_manager.py           # 多股票面板管理+缓存+扩展字段
├── llm/
│   └── client.py                 # Claude CLI 客户端 (stdin/file, 5次重试)
├── planning/
│   └── diversified_planner.py    # Stage 1: 多样化假设生成 (含基本面类别)
├── realization/
│   ├── operator_library.py       # 31个算子 + AST工具
│   └── factor_realizer.py        # Stage 2: 假设→代码 (自适应签名)
├── evolution/
│   ├── trajectory.py             # 轨迹数据结构
│   ├── mutation.py               # 定向变异 (诊断长度限制)
│   ├── crossover.py              # 段重组交叉
│   └── evolver.py                # Stage 3: 进化循环
├── evaluation/
│   ├── metrics.py                # IC, RankIC, Sharpe, MDD, Calmar
│   └── backtester.py             # 因子执行&评估 (自适应传参)
└── pool/
    ├── factor_pool.py            # Stage 4: 质量分级因子池
    ├── combiner.py               # 因子组合优化器
    └── adaptive_combiner.py      # 自适应动态调权
```
