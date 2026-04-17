"""Global configuration for QuantEvolve (A-share edition)."""

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def _find_claude_cli() -> str:
    """Find the claude CLI binary path."""
    path = shutil.which("claude")
    if path:
        return path
    for candidate in [
        Path.home() / ".local" / "bin" / "claude",
        Path("/usr/local/bin/claude"),
    ]:
        if candidate.exists():
            return str(candidate)
    return "claude"


@dataclass
class DataConfig:
    cache_dir: str = "data_cache"
    # Index universe
    index_code: str = "000300"  # 000300=CSI300, 000905=CSI500, 000852=CSI1000
    # If empty, will auto-fetch from index constituents
    universe: List[str] = field(default_factory=list)
    start_date: str = "2020-01-01"
    end_date: str = "2026-04-01"
    adjust: str = "qfq"  # 前复权
    train_ratio: float = 0.7
    ann_factor: int = 252  # A-share trading days per year
    fetch_interval: float = 0.2  # seconds between API calls (baostock TCP, fast)

    # ── 扩展字段 (V4): 基本面 + 估值 ──
    # 开启后将使用 AkShare 补充抓取 PE/PB/MV 等字段
    # 首次加载较慢 (每只股票需单独调用), 之后走 parquet 缓存
    enable_extended_fields: bool = False
    extended_fields: List[str] = field(default_factory=lambda: [
        "pe_ttm", "pb", "ps", "total_mv", "float_mv",
    ])

    # ── 资金流字段 (V4.1): 北向资金 + 融资融券 ──
    # 北向资金: 2024-08 后停止披露, 仅有历史数据
    # 融资融券: 需逐日拉取全市场切片, 首次很慢
    enable_flow_fields: bool = False
    flow_fields: List[str] = field(default_factory=lambda: [
        "northbound_hold_pct",   # 北向持股占A股比例 (%)
        "northbound_chg_pct",    # 北向持股日变化率 (%)
    ])
    akshare_fetch_interval: float = 2.0  # AkShare 限流较严


@dataclass
class LLMConfig:
    claude_cli: str = field(default_factory=_find_claude_cli)
    model: str = "sonnet"  # sonnet / opus / haiku
    max_tokens: int = 16000
    timeout: int = 300  # 5 min per call — mutation prompts can be long


@dataclass
class EvolutionConfig:
    num_initial_hypotheses: int = 10
    max_ast_depth: int = 12
    num_generations: int = 15
    population_size: int = 20
    mutation_rate: float = 0.6
    crossover_rate: float = 0.4
    elite_keep: int = 3
    max_pool_size: int = 400
    similarity_threshold: float = 0.85
    min_ic: float = 0.005   # A-share IC thresholds are lower with 300 stocks
    min_sharpe: float = 0.0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    output_dir: str = "output"

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.data.cache_dir, exist_ok=True)
