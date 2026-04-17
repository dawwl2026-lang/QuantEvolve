"""Data manager for A-share multi-stock OHLCV panels with parquet caching.

V4: 支持扩展字段 (PE/PB/MV) 通过 AkShare 补充抓取.
    BaoStock 仍作为价量数据主力源, AkShare 用于补充估值/资金面字段.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from loguru import logger

from quantevolve.config import DataConfig
from quantevolve.data.ashare_client import AShareClient


class DataManager:
    """Manages A-share multi-stock price data with parquet caching."""

    def __init__(self, config: DataConfig):
        self.config = config
        self.client = AShareClient(min_interval=config.fetch_interval)
        self.cache_dir = Path(config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._data: Dict[str, pd.DataFrame] = {}
        self._extended: Dict[str, pd.DataFrame] = {}  # code -> extended fields DF
        self._universe: List[str] = list(config.universe)

        # Lazy-init AkShare client, only when extended fields are requested
        self._ak_client = None

    def _resolve_universe(self) -> List[str]:
        """Get universe stock codes — from config or fetch index constituents."""
        if self._universe:
            return self._universe

        # Cache constituent list
        cons_cache = self.cache_dir / f"constituents_{self.config.index_code}.json"
        if cons_cache.exists():
            with open(cons_cache) as f:
                self._universe = json.load(f)
            logger.info(f"Loaded {len(self._universe)} constituents from cache")
        else:
            self._universe = self.client.get_index_constituents(self.config.index_code)
            with open(cons_cache, "w") as f:
                json.dump(self._universe, f)
            logger.info(f"Fetched and cached {len(self._universe)} constituents")

        return self._universe

    def _cache_path(self, code: str) -> Path:
        return self.cache_dir / f"{code}_{self.config.start_date}_{self.config.end_date}.parquet"

    def load_ticker(self, code: str, force_refresh: bool = False) -> pd.DataFrame:
        """Load a single stock, using parquet cache if available."""
        cache = self._cache_path(code)
        if cache.exists() and not force_refresh:
            df = pd.read_parquet(cache)
            logger.debug(f"Cache hit: {code} ({len(df)} bars)")
        else:
            df = self.client.get_daily(
                code, self.config.start_date, self.config.end_date, self.config.adjust
            )
            if not df.empty:
                df.to_parquet(cache)
                logger.debug(f"Fetched & cached: {code} ({len(df)} bars)")
        if not df.empty:
            self._data[code] = df
        return df

    def load_universe(self, force_refresh: bool = False) -> Dict[str, pd.DataFrame]:
        """Load all stocks in the universe."""
        universe = self._resolve_universe()
        total = len(universe)
        logger.info(f"Loading {total} stocks ({self.config.index_code})...")

        for i, code in enumerate(universe):
            try:
                self.load_ticker(code, force_refresh)
            except Exception as e:
                logger.warning(f"[{i+1}/{total}] {code} failed: {e}")
            if (i + 1) % 50 == 0:
                logger.info(f"  Progress: {i+1}/{total} loaded")

        logger.info(f"Loaded {len(self._data)}/{total} stocks successfully")
        self.client.logout()
        return self._data

    def get_panel(self, field: str = "close") -> pd.DataFrame:
        """Get cross-sectional panel (dates × stocks) for a given field."""
        if not self._data:
            self.load_universe()
        panels = {}
        for code, df in self._data.items():
            if field in df.columns:
                panels[code] = df[field]
        panel = pd.DataFrame(panels).sort_index()
        # Drop stocks with too many NaNs (< 50% valid data)
        min_valid = len(panel) * 0.5
        panel = panel.dropna(axis=1, thresh=int(min_valid))
        return panel

    def get_returns(self, period: int = 1) -> pd.DataFrame:
        """Get forward returns panel for factor evaluation."""
        close = self.get_panel("close")
        return close.pct_change(period).shift(-period)

    def train_test_split(self):
        """Return the train/test split date."""
        close = self.get_panel("close")
        idx = close.index
        split = int(len(idx) * self.config.train_ratio)
        return idx[split]

    def get_all_data(self) -> Dict[str, pd.DataFrame]:
        if not self._data:
            self.load_universe()
        return self._data

    def get_benchmark(self) -> pd.DataFrame:
        """Fetch index benchmark daily data for comparison."""
        cache = self.cache_dir / f"index_{self.config.index_code}.parquet"
        if cache.exists():
            return pd.read_parquet(cache)
        df = self.client.get_index_daily(
            self.config.index_code, self.config.start_date, self.config.end_date
        )
        if not df.empty:
            df.to_parquet(cache)
        return df

    # ════════════════════════════════════════════════════════════════════
    # Extended fields (V4): PE/PB/MV via AkShare
    # ════════════════════════════════════════════════════════════════════

    def _ensure_ak_client(self):
        if self._ak_client is None:
            from quantevolve.data.akshare_client import AkShareClient
            self._ak_client = AkShareClient(
                min_interval=self.config.akshare_fetch_interval
            )
            logger.info("AkShare client initialized for extended fields")

    def _ext_cache_path(self, code: str) -> Path:
        return self.cache_dir / (
            f"{code}_ext_{self.config.start_date}_{self.config.end_date}.parquet"
        )

    def load_ticker_extended(self, code: str, force_refresh: bool = False) -> pd.DataFrame:
        """Load extended fields (PE/PB/MV) for a single stock.

        Returns a DataFrame with columns subset of:
            pe_ttm, pe_static, pb, peg, ps, pcf,
            total_mv, float_mv, total_share, float_share
        Index: DatetimeIndex
        """
        cache = self._ext_cache_path(code)
        if cache.exists() and not force_refresh:
            df = pd.read_parquet(cache)
            logger.debug(f"Ext cache hit: {code} ({len(df)} bars)")
        else:
            self._ensure_ak_client()
            df = self._ak_client.get_valuation(
                code,
                start_date=self.config.start_date,
                end_date=self.config.end_date,
            )
            if not df.empty:
                df.to_parquet(cache)
                logger.debug(f"Ext fetched & cached: {code} ({len(df)} bars)")
            else:
                logger.debug(f"Ext fetch empty: {code}")

        if not df.empty:
            self._extended[code] = df
        return df

    def load_universe_extended(self, force_refresh: bool = False) -> Dict[str, pd.DataFrame]:
        """Load extended fields for all stocks in the universe.

        ⚠ 首次运行较慢 (AkShare 每只约 2-3s), 之后走本地 parquet 缓存.
        """
        if not self.config.enable_extended_fields:
            logger.warning("enable_extended_fields=False, skip extended loading")
            return {}

        # 价量必须先加载, 复用 universe
        universe = list(self._data.keys()) if self._data else self._resolve_universe()
        total = len(universe)
        logger.info(f"Loading extended fields for {total} stocks (AkShare)...")

        success = 0
        for i, code in enumerate(universe):
            try:
                df = self.load_ticker_extended(code, force_refresh)
                if not df.empty:
                    success += 1
            except Exception as e:
                logger.warning(f"[ext {i+1}/{total}] {code} failed: {e}")
            if (i + 1) % 20 == 0:
                logger.info(f"  Extended progress: {i+1}/{total} ({success} OK)")

        logger.info(f"Loaded extended fields: {success}/{total} stocks")
        return self._extended

    def get_extended_panel(self, field: str) -> pd.DataFrame:
        """Get cross-sectional panel for an extended field (e.g. 'pe_ttm', 'pb').

        If not yet loaded, triggers universe-level fetch.
        Returned panel is aligned to the price panel's date index to ensure
        factor execution stays coherent.
        """
        if field not in self.config.extended_fields:
            logger.warning(f"Field '{field}' not in configured extended_fields")

        if not self._extended:
            self.load_universe_extended()

        panels = {}
        for code, df in self._extended.items():
            if field in df.columns:
                panels[code] = df[field]

        if not panels:
            logger.warning(f"No data for extended field: {field}")
            return pd.DataFrame()

        panel = pd.DataFrame(panels).sort_index()

        # Align to price panel's trading calendar
        close_panel = self.get_panel("close")
        panel = panel.reindex(close_panel.index).ffill(limit=5)

        # Drop stocks with too many NaNs
        min_valid = len(panel) * 0.5
        panel = panel.dropna(axis=1, thresh=int(min_valid))
        return panel

    # ════════════════════════════════════════════════════════════════════
    # Flow fields (V4.1): 北向资金
    # ════════════════════════════════════════════════════════════════════

    def _nb_cache_path(self, code: str) -> Path:
        return self.cache_dir / f"{code}_nb_{self.config.start_date}_{self.config.end_date}.parquet"

    def load_ticker_northbound(self, code: str, force_refresh: bool = False) -> pd.DataFrame:
        """Load northbound holding history for a single stock.

        ⚠ Data stops at 2024-08-16 (regulatory disclosure halt).

        Returns DataFrame with: hold_pct (持股占A股%), today_change_shares
        """
        cache = self._nb_cache_path(code)
        if cache.exists() and not force_refresh:
            df = pd.read_parquet(cache)
        else:
            self._ensure_ak_client()
            df = self._ak_client.get_northbound_holding(
                code,
                start_date=self.config.start_date,
                end_date=self.config.end_date,
            )
            if not df.empty:
                df.to_parquet(cache)

        return df

    def load_universe_northbound(self, force_refresh: bool = False) -> dict:
        """Load northbound data for all stocks.

        ⚠ 首次加载非常慢 (~3s/只 × 300-500只 = 15-25 分钟), 之后走缓存.
        """
        if not self.config.enable_flow_fields:
            return {}

        universe = list(self._data.keys()) if self._data else self._resolve_universe()
        total = len(universe)
        logger.info(f"Loading northbound data for {total} stocks...")

        nb_data = {}
        for i, code in enumerate(universe):
            try:
                df = self.load_ticker_northbound(code, force_refresh)
                if not df.empty:
                    nb_data[code] = df
            except Exception as e:
                logger.debug(f"[nb {i+1}/{total}] {code}: {e}")
            if (i + 1) % 50 == 0:
                logger.info(f"  Northbound progress: {i+1}/{total} ({len(nb_data)} OK)")

        logger.info(f"Northbound loaded: {len(nb_data)}/{total}")
        return nb_data

    def get_northbound_panel(self, field: str = "hold_pct") -> pd.DataFrame:
        """Get northbound holding panel.

        Fields:
          - hold_pct: 北向持股占A股比例 (%)
          - today_change_shares: 当日增持股数

        Returns panel aligned to price panel dates. NaN after 2024-08-16.
        """
        nb_data = self.load_universe_northbound()
        if not nb_data:
            return pd.DataFrame()

        panels = {}
        for code, df in nb_data.items():
            if field in df.columns:
                panels[code] = df[field]

        if not panels:
            return pd.DataFrame()

        panel = pd.DataFrame(panels).sort_index()
        close_panel = self.get_panel("close")
        panel = panel.reindex(close_panel.index).ffill(limit=5)
        min_valid = len(panel) * 0.3  # Lower threshold — NB data has gaps
        panel = panel.dropna(axis=1, thresh=int(min_valid))

        # Derive change rate: daily pct change in hold_pct
        if field == "hold_pct":
            # Also store the change panel for convenience
            self._nb_hold_pct_panel = panel
            self._nb_chg_panel = panel.pct_change().clip(-0.5, 0.5)

        return panel
