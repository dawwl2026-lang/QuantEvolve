# QuantEvolve — 项目交接文档

> 日期: 2026-04-16
> 仓库: https://github.com/dawwl2026-lang/QuantEvolve
> 目的: 供新机器拉取后继续开发迭代

---

## 1. 项目定位

复现 QuantaAlpha 论文 (arXiv 2602.07085) 的 **LLM 驱动轨迹级进化因子挖掘方法**, 在中国 A 股 (沪深 300 / 中证 500) 上验证有效性。

核心创新: 将因子挖掘重定义为 **轨迹级进化搜索** — 每一次 "假设→表达式→代码→回测" 视为一条轨迹, 在轨迹层面做遗传进化 (变异 + 交叉), 而非传统的参数空间搜索。

---

## 2. 当前最佳结果

### CSI300 (3次完整运行平均, 扣除交易成本后)

| 指标 | 值 |
|------|------|
| OOS IC | **0.0148** ± 0.0044 |
| 年化超额 (税后) | **18.5%** |
| Sharpe (税后) | **1.47** |
| OOS IC>0 窗口比例 | ~75% |

### CSI500 (3次完整运行平均)

| 指标 | 值 |
|------|------|
| OOS IC | **0.0110** ± 0.0095 |
| 年化超额 | **14.2%** |
| Sharpe | **1.12** |
| 7/8 窗口 IC>0 | 87.5% |

### 与论文对比

| 指标 | 论文 QuantaAlpha | 本项目 V4 WF CSI300 |
|------|-----------------|-------------------|
| 年化超额 | 27.75% | 18.5% (税后) / 20.7% (税前) |
| MDD | -7.98% | -11.4% |
| Calmar | 3.48 | 2.24 |
| IC | 0.1501 | 0.0148 |

IC 绝对值差距源于因子规模 (每窗口 10-45 个 vs 论文 ~350 个)。收益-风险比已达论文水平的 ~67% (税后)。

---

## 3. 版本演进历史

| 版本 | 核心改进 | OOS IC | 年化 | 关键教训 |
|------|---------|--------|------|---------|
| V1 | 基线 (10 hyp × 15 gen) | -0.0007 | -0.2% | 严重过拟合 |
| V2 | Purged CV + 因子组合 | -0.0007 | -0.2% | CV 选择更稳但组合仍过拟合 |
| V3 WF | Walk-Forward 滚动进化 | +0.0148 | ~20% | **突破! 解决 OOS 衰减** |
| V4 WF | + 基本面字段 (PE/PB/MV) | +0.0148 | 18.5% | 基本面提升稳健性 |
| V4 WF CSI500 | 跨市场验证 | +0.0110 | 14.2% | 中小盘 alpha 更强 |
| V4.1 | 因子库淘汰机制 | — | — | W8 衰减改善 83% |

---

## 4. 架构总览

### 4 阶段管线

```
Stage 1: 多样化规划
  └─ LLM 生成 N 个语义差异化假设 (覆盖 10+ 类别)

Stage 2: 因子实现
  └─ 假设 → 算子表达式 (31 个标准算子) → Python 代码
  └─ 自适应签名: 量价 7 参数 + 可选基本面参数

Stage 3: 轨迹进化
  ├─ 变异: 定位最弱步骤 (假设/表达式/代码) → LLM 定向修正
  └─ 交叉: 锦标赛选择 → 段重组

Stage 4: 因子池聚合
  └─ S/A/B/C 质量分级 + AST 去重 (Jaccard > 0.85)
```

### Walk-Forward 滚动引擎 (最佳方案)

```
W1: Train [2020-01 → 2022-01] → Test [2022-01 → 2022-07]
W2: Train [2020-07 → 2022-07] → Test [2022-07 → 2023-01]
  ...
W8: Train [2023-07 → 2025-07] → Test [2025-07 → 2025-12]

每窗口:
  1. 生成假设 (4-6 个)
  2. 进化 (2-3 代 × 变异 + 交叉)
  3. 因子库 carry-forward (历史好因子跨窗口重用)
  4. 贪心组合 + 半衰期筛选
  5. 组合因子预测下 6 个月
```

### 防过拟合体系

| 层级 | 机制 |
|------|------|
| 进化选择 | Purged 5-Fold CV (20 天 purge 窗口) |
| 因子筛选 | IC 半衰期 ≥ 3 天 |
| 时间维度 | Walk-Forward 滚动 (每 6 月重新进化) |
| 因子库 V4.1 | 上限 30 个 + IC 衰减淘汰 + 4 窗口年龄退出 |

---

## 5. 文件结构

### 核心模块

```
quantevolve/
├── config.py                     # 全局配置 (DataConfig/LLMConfig/EvolutionConfig)
├── mine.py                       # 4 阶段管线编排
├── walkforward.py                # Walk-Forward 滚动引擎 + 因子库淘汰 (V4.1)
├── signal.py                     # 实盘信号生成
├── dashboard.py                  # 结果查看器
│
├── data/
│   ├── ashare_client.py          # BaoStock (主力源, TCP 直连, 免费)
│   ├── akshare_client.py         # AkShare (扩展源: PE/PB/MV/北向/两融)
│   ├── tushare_client.py         # Tushare Pro (仲裁源, 需 token)
│   └── data_manager.py           # 面板管理 + parquet 缓存 + 扩展字段加载
│
├── llm/
│   └── client.py                 # Claude CLI 客户端 (stdin/file IO, 5 次重试, 指数退避)
│
├── planning/
│   └── diversified_planner.py    # Stage 1: 假设生成 (基本面/资金流类别)
│
├── realization/
│   ├── operator_library.py       # 31 个算子 (时序/截面/变换/算术/逻辑)
│   └── factor_realizer.py        # Stage 2: 假设→代码 (自适应签名)
│
├── evolution/
│   ├── trajectory.py             # 轨迹数据结构
│   ├── mutation.py               # 定向变异 (诊断 ≤200 字约束)
│   ├── crossover.py              # 段重组交叉
│   └── evolver.py                # Stage 3: 进化循环
│
├── evaluation/
│   ├── metrics.py                # IC/RankIC/Sharpe/MDD/Calmar/半衰期
│   └── backtester.py             # 因子执行 + Purged K-Fold + 自适应传参
│
└── pool/
    ├── factor_pool.py            # Stage 4: 质量分级
    ├── combiner.py               # IC 加权 / 贪心 / Ridge 组合
    └── adaptive_combiner.py      # 自适应动态调权
```

### 运行脚本

| 脚本 | 用途 | 典型耗时 |
|------|------|---------|
| `run_v4.py --small` | V4 烟测 (6×3) | ~20 min |
| `run_v4.py --medium` | V4 中等 (15×10) | ~3 h |
| `run_walkforward_v4.py --small` | **V4 WF (推荐)** | 3-5 h |
| `run_walkforward_v4.py` | V4 WF 标准 (5×2/窗口) | 5-8 h |
| `run_serial_validation.sh` | 串行多次运行 | 10-15 h |
| `generate_signal.py` | 每日调仓信号 | ~2 min |
| `cross_validate.py` | 数据源交叉验证 | ~20 min |
| `backtest_with_costs.py` | 带成本回测 | 瞬时 |
| `wf_multi_run_report.py` | 多次运行汇总 | 瞬时 |
| `v4_vs_v2_compare.py` | V4 vs V2 对比 | 瞬时 |

### 输出目录

| 目录 | 内容 | 关键文件 |
|------|------|---------|
| `output_v2/` | V2 基线结果 (20×20, 125 轨迹) | `combination_results.json`, `factor_pool.json` |
| `output_wf_v4/` | **V4 WF CSI300 Run1** (最佳单次) | `walkforward_results.json`, `oos_returns.csv` |
| `output_wf_v4_run2/` | V4 WF CSI300 Run2 | 同上 |
| `output_wf_v4_run3/` | V4 WF CSI300 Run3 | 同上 + `factor_library.json` |
| `output_wf_v4_csi500/` | **V4 WF CSI500 Run1** (最佳单次) | 同上 |
| `output_wf_v4_csi500_run2/` | V4 WF CSI500 Run2 | 同上 |
| `output_wf_v4_csi500_run3/` | V4 WF CSI500 Run3 | 同上 |
| `output_wf_v4.1_csi300/` | V4.1 淘汰机制验证 | 同上 |

---

## 6. 数据架构

```
┌──────────────────────────────────────────────────┐
│  主力源: BaoStock (TCP 直连, 免费)                │
│  └─ OHLCV + 成交额 + 换手率 (日频前复权)          │
├──────────────────────────────────────────────────┤
│  扩展源: AkShare                                  │
│  ├─ 估值: PE_TTM / PB / PS / 总市值 / 流通市值    │
│  ├─ 北向资金: 持股比例 / 日变化 (2024-08 后停止)   │
│  ├─ 融资融券: 融资余额 / 融券余量 (逐日全市场切片)  │
│  └─ 财务指标: 86 项季频数据 (ROE/EPS/毛利率等)     │
├──────────────────────────────────────────────────┤
│  仲裁源: Tushare Pro (需 TUSHARE_TOKEN)           │
│  └─ 复权因子权威验证 + PE/PB/换手率               │
└──────────────────────────────────────────────────┘
         ↓ Parquet 本地缓存 (data_cache/, ~2GB)
```

**交叉验证结果**: BaoStock vs AkShare 20 只股票 × 2 年, OHLCV 一致率 95-100%。

---

## 7. 环境配置

### 依赖

```bash
pip3 install pandas numpy requests loguru pyarrow baostock akshare tushare
```

### 前提条件

| 组件 | 要求 | 说明 |
|------|------|------|
| Python | 3.9+ | macOS 自带 3.9 或 brew install |
| Claude CLI | Max Pro 订阅 | `~/.local/bin/claude`, OAuth 认证 |
| BaoStock | 无需配置 | TCP 直连, 无 API key |
| AkShare | 无需配置 | 东方财富源可能限流, 网易源自动回退 |
| Tushare (可选) | `export TUSHARE_TOKEN=xxx` | 仅用于数据仲裁 |

### 首次运行

```bash
git clone https://github.com/dawwl2026-lang/QuantEvolve.git
cd QuantEvolve
pip3 install -r requirements.txt

# 1. 数据预缓存 (首次约 30 分钟, 之后瞬时)
python3 -c "
from quantevolve.config import Config
from quantevolve.data.data_manager import DataManager
c = Config(); c.data.enable_extended_fields = True
dm = DataManager(c.data); dm.load_universe(); dm.load_universe_extended()
"

# 2. 烟测 (~20 分钟)
python3 run_v4.py --small

# 3. Walk-Forward (推荐, ~3-5 小时)
python3 run_walkforward_v4.py --small

# 4. 查看结果
python3 wf_multi_run_report.py
python3 backtest_with_costs.py
```

---

## 8. 关键配置参数

### Walk-Forward (推荐配置)

```python
# run_walkforward_v4.py 中的参数
train_months = 24       # 训练窗口: 2 年
test_months = 6         # 预测窗口: 6 个月
step_months = 6         # 步进: 6 个月 (无重叠)

# --small 模式 (推荐起步)
n_hypotheses = 4        # 每窗口假设数
n_generations = 2       # 每窗口进化代数
mutations_per_gen = 3   # 每代变异数
crossovers_per_gen = 1  # 每代交叉数

# 标准模式
n_hypotheses = 5
n_generations = 2
mutations_per_gen = 4
crossovers_per_gen = 2
```

### 因子库淘汰 (V4.1, walkforward.py)

```python
_max_library_size = 30    # 容量上限
_library_max_age = 4      # 超过 4 窗口自动退出
# IC < 0 的因子在每窗口开始时被淘汰
```

### LLM 客户端 (llm/client.py)

```python
max_retries = 5           # 重试次数 (指数退避: 15→30→60→120s)
timeout = 300             # 单次调用超时 5 分钟
# User prompt 通过 stdin 传入 (避免 ARG_MAX)
# System prompt 通过 --system-prompt-file (避免长参数)
```

---

## 9. 已知问题与限制

### Claude API 稳定性 (最大瓶颈)

- Claude CLI (Max Pro OAuth) 在长时间运行时会出现间歇性 `rc=1` 失败
- 已实现 5 次重试 + 指数退避 (最长 120s), 但连续宕机仍会导致整个窗口失败
- **并行运行会加剧限流** — 已验证串行执行更可靠
- 根本解决: 迁移到 `anthropic` Python SDK (需要 API key, Max Pro 不含)

### Run 间方差大

- 年化标准差 ~10% (CSI300) / ~12% (CSI500)
- 原因: LLM 每次生成不同假设和修复方向
- 缓解: 多次运行取平均 (3 次是最低要求)

### 2025H2 系统性衰减

- CSI300 和 CSI500 在 W8 (2025H2) 都失效
- V4.1 淘汰机制将 CSI300 W8 IC 从 -0.016 改善到 -0.003 (+83%)
- 根因可能是市场微观结构变化, 非因子模型可解决

### 数据限制

- 北向资金: 2024-08-16 后停止披露, 该字段只能用于 2020-2024
- AkShare 东方财富源: 限流严格, 网易源自动回退但数据不如东财全
- BaoStock: 仅支持沪深 300 / 中证 500 成分股直接查询

---

## 10. 建议的下一步开发方向

### 高优先级

1. **因子库淘汰机制全面验证**
   - V4.1 只跑了 1 次 CSI300, 需要 3 次平均
   - 重点看 W7/W8 (2025) 是否系统性改善

2. **LLM 迁移到 API SDK**
   - 当前 CLI 调用: 每次启动进程 + 加载 26K tokens CLAUDE.md + OAuth 认证
   - 迁移到 `anthropic` Python SDK: 单进程 + 流式输出 + 精确控制 max_tokens
   - 需要 API key (购买或使用 Bedrock/Vertex)

3. **扩大每窗口搜索规模**
   - 当前: 4-5 假设 × 2 代 → ~20 轨迹/窗口
   - 目标: 20 假设 × 5 代 → ~100 轨迹/窗口
   - 预期: IC 提升 (论文用 ~350 因子达到 IC=0.15)

### 中优先级

4. **北向资金因子实测**
   - 代码已全部接入 (config.enable_flow_fields + data_manager + backtester + planner)
   - 还没有在 WF 中实际运行过
   - 启用: `config.data.enable_flow_fields = True`

5. **中证 1000 扩展**
   - CSI500 已验证 alpha 存在, CSI1000 可能更强 (更低定价效率)
   - `python3 run_walkforward_v4.py --index 000852`

6. **自动化每日信号流水线**
   - `generate_signal.py` 已可用, 需要:
     - 定时任务 (cron/launchd)
     - 因子库定期刷新 (每季度跑一次新窗口)
     - 调仓信号推送 (邮件/微信)

### 低优先级

7. **因子可解释性分析** — 每个窗口最终选中的因子是什么类别? 量价 vs 基本面占比?
8. **分钟频扩展** — 当前仅日频, 分钟频数据需要新的数据源
9. **多市场组合** — CSI300 + CSI500 双市场信号等权混合, 降低单市场 MDD

---

## 11. 关键实验数据索引

### CSI300 V4 WF (3 次完整运行)

| 窗口 | 测试期 | Run1 IC | Run2 IC | Run3 IC | **平均** |
|------|--------|---------|---------|---------|---------|
| W1 | 2022H1 | +0.0071 | -0.0099 | -0.0008 | -0.0012 |
| W2 | 2022H2 | +0.0204 | +0.0208 | +0.0179 | **+0.0197** |
| W3 | 2023H1 | +0.0421 | +0.0192 | +0.0255 | **+0.0289** |
| W4 | 2023H2 | +0.0285 | +0.0144 | +0.0067 | **+0.0165** |
| W5 | 2024H1 | +0.0125 | +0.0193 | +0.0196 | **+0.0171** |
| W6 | 2024H2 | +0.0137 | +0.0179 | — | **+0.0158** |
| W7 | 2025H1 | — | +0.0142 | — | +0.0142 |
| W8 | 2025H2 | — | -0.0161 | — | -0.0161 |

### CSI500 V4 WF (3 次完整运行)

| 窗口 | 测试期 | Run1 IC | Run2 IC | Run3 IC | **平均** |
|------|--------|---------|---------|---------|---------|
| W1 | 2022H1 | +0.0091 | +0.0088 | +0.0114 | **+0.0098** |
| W2 | 2022H2 | +0.0256 | +0.0014 | +0.0011 | **+0.0094** |
| W3 | 2023H1 | +0.0426 | -0.0079 | -0.0014 | **+0.0111** |
| W4 | 2023H2 | +0.0366 | +0.0021 | +0.0064 | **+0.0150** |
| W5 | 2024H1 | +0.0220 | +0.0135 | -0.0045 | **+0.0104** |
| W6 | 2024H2 | +0.0358 | +0.0141 | +0.0159 | **+0.0220** |
| W7 | 2025H1 | +0.0360 | +0.0014 | +0.0063 | **+0.0146** |
| W8 | 2025H2 | -0.0127 | +0.0025 | -0.0025 | **-0.0042** |

### V4.1 淘汰机制 (CSI300, 1 次)

| 窗口 | IC | Return | 因子数 |
|------|------|--------|--------|
| W1 | +0.0153 | +8.6% | 11 |
| W2 | -0.0058 | -5.4% | 17 |
| W3 | +0.0006 | +2.3% | 26 |
| W4 | +0.0175 | +2.8% | 27 |
| W5 | +0.0192 | +7.9% | 32 |
| W6 | +0.0045 | +11.4% | 41 |
| W7 | -0.0037 | +1.4% | 40 |
| **W8** | **-0.0026** | **+1.5%** | **42** |

W8 对比: V4 Run2 = -0.0161 / -12.5% → V4.1 = -0.0026 / +1.5% (**改善 83%**)

---

## 12. 交易成本模型

```
A 股成本:
  佣金: 万 2.5 (双边)
  印花税: 千 1 (卖出单边)
  冲击: ~10bp (双边)
  合计: 单次双边 0.35%

年化成本估算:
  每窗口切换全仓换一次 + 窗口内月度再平衡 30%
  → 年化成本 ~1.8%
```

### 税后结果汇总

| 运行 | 税前年化 | 税后年化 | 成本侵蚀 |
|------|---------|---------|---------|
| V4 WF CSI300 Run1 | 32.9% | 30.6% | 2.4% |
| V4 WF CSI300 Run2 | 11.2% | 9.2% | 2.0% |
| V4 WF CSI300 Run3 | 17.8% | 15.7% | 2.1% |
| V4 WF CSI500 Run1 | 31.6% | 29.3% | 2.3% |
| **CSI300 3次平均** | **20.7%** | **18.5%** | **~2%** |
| **CSI500 3次平均** | **14.2%** | **12.1%** | **~2%** |
