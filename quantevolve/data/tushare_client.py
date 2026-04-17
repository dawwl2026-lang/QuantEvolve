"""
Tushare Pro 数据客户端 - 作为第三方仲裁数据源.

定位: 量化圈公认的复权因子计算最权威, 用于解决 BaoStock 与 AkShare 之间的争议.

注册: https://tushare.pro
免费 token: 注册即送 100 积分, 足够日频数据查询
环境变量: TUSHARE_TOKEN=xxxxx (推荐) 或构造时传入

pip install tushare
"""

import os
import time
from typing import List, Optional

import pandas as pd
from loguru import logger


class TushareClient:
    """Tushare Pro A股数据客户端."""

    def __init__(
        self,
        token: Optional[str] = None,
        min_interval: float = 0.3,
        max_retries: int = 3,
    ):
        import tushare as ts

        self._token = token or os.environ.get("TUSHARE_TOKEN")
        if not self._token:
            raise ValueError(
                "Tushare token 未提供. 请设置环境变量 TUSHARE_TOKEN "
                "或在构造时传入 token 参数. 注册地址: https://tushare.pro"
            )

        ts.set_token(self._token)
        self._pro = ts.pro_api()
        self._ts = ts
        self._last_request_time = 0.0
        self._min_interval = min_interval
        self._max_retries = max_retries

    # ─── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _to_ts_code(symbol: str) -> str:
        """6位代码转 Tushare 格式: 600519 -> 600519.SH"""
        if symbol.startswith(("6", "9")):
            return f"{symbol}.SH"
        elif symbol.startswith(("0", "3")):
            return f"{symbol}.SZ"
        elif symbol.startswith(("4", "8")):
            return f"{symbol}.BJ"
        return f"{symbol}.SH"

    @staticmethod
    def _from_ts_code(ts_code: str) -> str:
        """Tushare 格式转 6位代码: 600519.SH -> 600519"""
        return ts_code.split(".")[0]

    @staticmethod
    def _fmt_date(date: str) -> str:
        """YYYY-MM-DD -> YYYYMMDD"""
        return date.replace("-", "")

    def _throttle(self):
        elapsed = time.time() - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_time = time.time()

    def _retry(self, func, name: str, **kwargs):
        """通用重试包装."""
        for attempt in range(1, self._max_retries + 1):
            self._throttle()
            try:
                return func(**kwargs)
            except Exception as e:
                if attempt < self._max_retries:
                    wait = self._min_interval * attempt * 2
                    logger.debug(f"Tushare {name}: attempt {attempt} failed, retry in {wait:.1f}s - {e}")
                    time.sleep(wait)
                else:
                    logger.warning(f"Tushare {name}: all attempts failed - {e}")
                    return None

    # ─── Index constituents ─────────────────────────────────────────────

    def get_index_constituents(self, index_code: str = "000300") -> List[str]:
        """获取指数成分股 (最新).

        Args:
            index_code: "000300" / "000905" / "000852"
        """
        # Tushare 指数成分接口需要 ts_code 后缀
        suffix_map = {"000300": "SH", "000905": "SH", "000852": "SH"}
        suffix = suffix_map.get(index_code, "SH")
        ts_index = f"{index_code}.{suffix}"

        df = self._retry(
            self._pro.index_weight,
            name=f"index_weight {ts_index}",
            index_code=ts_index,
        )

        if df is None or df.empty:
            return []

        # 取最近一期
        latest = df["trade_date"].max()
        df = df[df["trade_date"] == latest]

        stocks = df["con_code"].apply(self._from_ts_code).tolist()
        logger.info(f"Tushare index {index_code}: {len(stocks)} constituents (as of {latest})")
        return stocks

    # ─── Daily OHLCV ────────────────────────────────────────────────────

    def get_daily(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """获取个股日频 OHLCV (含复权).

        Tushare 复权方式:
            adjust='' : 不复权
            adjust='qfq' : 前复权 (用 ts.pro_bar 接口)
            adjust='hfq' : 后复权

        Returns:
            DataFrame with columns: open, high, low, close, volume, amount, turnover
            Index: DatetimeIndex
        """
        ts_code = self._to_ts_code(symbol)

        # 使用 pro_bar 接口, 它支持自动复权
        adj_map = {"qfq": "qfq", "hfq": "hfq", "": None}
        ts_adj = adj_map.get(adjust)

        for attempt in range(1, self._max_retries + 1):
            self._throttle()
            try:
                df = self._ts.pro_bar(
                    ts_code=ts_code,
                    start_date=self._fmt_date(start_date),
                    end_date=self._fmt_date(end_date),
                    adj=ts_adj,
                    freq="D",
                )

                if df is None or df.empty:
                    return pd.DataFrame()

                # Tushare 字段: trade_date, open, high, low, close, vol, amount
                # vol 单位: 手 (100股), amount 单位: 千元
                df = df.rename(columns={
                    "trade_date": "date",
                    "vol": "volume",
                })

                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date").sort_index()

                # 单位统一: vol 手→股, amount 千元→元
                if "volume" in df.columns:
                    df["volume"] = df["volume"] * 100  # 手→股
                if "amount" in df.columns:
                    df["amount"] = df["amount"] * 1000  # 千元→元

                # 类型转换
                for c in ["open", "high", "low", "close", "volume", "amount"]:
                    if c in df.columns:
                        df[c] = pd.to_numeric(df[c], errors="coerce")

                # 计算换手率 (Tushare pro_bar 不直接返回, 需另外查询)
                # 这里先留空, 调用 get_daily_basic 才有
                if "turnover" not in df.columns:
                    df["turnover"] = pd.NA

                keep = ["open", "high", "low", "close", "volume", "amount", "turnover"]
                df = df[[c for c in keep if c in df.columns]]
                df = df[df["close"].notna() & (df["close"] > 0)]

                return df

            except Exception as e:
                if attempt < self._max_retries:
                    time.sleep(self._min_interval * attempt * 2)
                else:
                    logger.warning(f"Tushare daily {symbol}: {e}")
                    return pd.DataFrame()

    def get_daily_basic(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """获取每日指标: PE/PB/PS/换手率/总市值/流通市值 等.

        这是 Tushare 的"基本面+估值"接口, 数据质量公认权威.

        Returns:
            DataFrame with columns: close, turnover, pe, pe_ttm, pb, ps_ttm,
            total_mv, float_mv, circ_mv, total_share, float_share
        """
        ts_code = self._to_ts_code(symbol)

        df = self._retry(
            self._pro.daily_basic,
            name=f"daily_basic {symbol}",
            ts_code=ts_code,
            start_date=self._fmt_date(start_date),
            end_date=self._fmt_date(end_date),
        )

        if df is None or df.empty:
            return pd.DataFrame()

        df = df.rename(columns={
            "trade_date": "date",
            "turnover_rate": "turnover",
            "turnover_rate_f": "turnover_float",
            "ps_ttm": "ps",
            "circ_mv": "float_mv",
        })

        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()

        # 单位: 总市值/流通市值原单位是万元, 转为元
        for col in ["total_mv", "float_mv"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce") * 10000

        numeric = ["close", "turnover", "turnover_float", "pe", "pe_ttm",
                   "pb", "ps", "total_share", "float_share"]
        for c in numeric:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        return df
