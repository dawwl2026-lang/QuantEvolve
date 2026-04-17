"""
A-share data client via AkShare (东方财富/新浪/同花顺 aggregator).

Used as:
1. Cross-validation source against BaoStock (price/volume)
2. Extended fields source: 北向资金/融资融券/估值/财务

pip install akshare
"""

import time
from typing import List, Optional

import pandas as pd
from loguru import logger


class AkShareClient:
    """A-share market data client using AkShare."""

    def __init__(self, min_interval: float = 2.0, max_retries: int = 3):
        import akshare as ak
        self._ak = ak
        self._last_request_time = 0.0
        self._min_interval = min_interval
        self._max_retries = max_retries

    def get_index_constituents(self, index_code: str = "000300") -> List[str]:
        """Get constituent stock codes for an index.

        Args:
            index_code: "000300" (CSI300), "000905" (CSI500)

        Returns:
            List of 6-digit stock codes, e.g. ["600519", "000858", ...]
        """
        self._throttle()

        try:
            if index_code == "000300":
                df = self._ak.index_stock_cons_csindex(symbol="000300")
            elif index_code == "000905":
                df = self._ak.index_stock_cons_csindex(symbol="000905")
            else:
                df = self._ak.index_stock_cons_csindex(symbol=index_code)

            # The column is '成分券代码' (constituent code), not '指数代码' (index code)
            code_col = None
            for col in df.columns:
                if "成分" in col and "代码" in col:
                    code_col = col
                    break
            if code_col is None:
                for col in df.columns:
                    if "代码" in col and "指数" not in col:
                        code_col = col
                        break
            if code_col is None:
                code_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

            stocks = df[code_col].astype(str).str.zfill(6).tolist()
            logger.info(f"AkShare index {index_code}: {len(stocks)} constituents")
            return stocks

        except Exception as e:
            logger.error(f"AkShare get_index_constituents failed: {e}")
            return []

    def get_daily(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """Fetch daily OHLCV for a single stock.

        Args:
            symbol: 6-digit stock code, e.g. "600519"
            start_date: "YYYY-MM-DD"
            end_date: "YYYY-MM-DD"
            adjust: "qfq" (forward), "hfq" (backward), "" (none)

        Returns:
            DataFrame with columns: open, high, low, close, volume, amount, turnover
            Index is DatetimeIndex named "date".
        """
        # Try 东方财富 source first, fallback to 网易财经
        df = self._fetch_eastmoney(symbol, start_date, end_date, adjust)
        if df is not None and not df.empty:
            return df

        logger.debug(f"AkShare {symbol}: 东方财富失败, 尝试网易财经源")
        df = self._fetch_163(symbol, start_date, end_date, adjust)
        if df is not None and not df.empty:
            return df

        return pd.DataFrame()

    def _fetch_eastmoney(
        self, symbol: str, start_date: str, end_date: str, adjust: str,
    ) -> pd.DataFrame:
        """Fetch from 东方财富 via stock_zh_a_hist."""
        adj_map = {"qfq": "qfq", "hfq": "hfq", "": ""}
        ak_adjust = adj_map.get(adjust, "qfq")

        for attempt in range(1, self._max_retries + 1):
            self._throttle()
            try:
                df = self._ak.stock_zh_a_hist(
                    symbol=symbol,
                    period="daily",
                    start_date=start_date.replace("-", ""),
                    end_date=end_date.replace("-", ""),
                    adjust=ak_adjust,
                )
                if df is None or df.empty:
                    return pd.DataFrame()

                col_map = {
                    "日期": "date", "开盘": "open", "收盘": "close",
                    "最高": "high", "最低": "low", "成交量": "volume",
                    "成交额": "amount", "换手率": "turnover",
                }
                return self._standardize(df, col_map)

            except Exception as e:
                if attempt < self._max_retries:
                    wait = self._min_interval * attempt * 2
                    logger.debug(f"AkShare {symbol}: eastmoney attempt {attempt} failed, retry in {wait:.1f}s")
                    time.sleep(wait)
                else:
                    return None

    def _fetch_163(
        self, symbol: str, start_date: str, end_date: str, adjust: str,
    ) -> pd.DataFrame:
        """Fetch from 网易财经 via stock_zh_a_daily."""
        adj_map = {"qfq": "qfq", "hfq": "hfq", "": ""}
        ak_adjust = adj_map.get(adjust, "qfq")

        # 网易源需要 sh/sz 前缀
        prefix = "sh" if symbol.startswith(("6", "9")) else "sz"
        ak_symbol = f"{prefix}{symbol}"

        for attempt in range(1, self._max_retries + 1):
            self._throttle()
            try:
                df = self._ak.stock_zh_a_daily(
                    symbol=ak_symbol,
                    start_date=start_date.replace("-", ""),
                    end_date=end_date.replace("-", ""),
                    adjust=ak_adjust,
                )
                if df is None or df.empty:
                    return pd.DataFrame()

                # 网易源 turnover 是小数 (0.0026), 转换为百分比 (0.26)
                if "turnover" in df.columns:
                    df["turnover"] = df["turnover"] * 100

                col_map = {}  # 网易源列名已经是英文
                return self._standardize(df, col_map)

            except Exception as e:
                if attempt < self._max_retries:
                    wait = self._min_interval * attempt * 2
                    logger.debug(f"AkShare {symbol}: 163 attempt {attempt} failed, retry in {wait:.1f}s")
                    time.sleep(wait)
                else:
                    return None

    def _standardize(self, df: pd.DataFrame, col_map: dict) -> pd.DataFrame:
        """Standardize DataFrame to common format."""
        if col_map:
            df = df.rename(columns=col_map)

        # Ensure date index
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date").sort_index()
        elif not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()

        # Keep only standard columns
        keep_cols = ["open", "high", "low", "close", "volume", "amount", "turnover"]
        available = [c for c in keep_cols if c in df.columns]
        df = df[available]

        for c in available:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        df = df[df["close"].notna() & (df["close"] > 0)]
        return df

    def _throttle(self):
        elapsed = time.time() - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_time = time.time()

    # ════════════════════════════════════════════════════════════════════
    # Extended fields: 估值/北向资金/融资融券/财务
    # 用于扩展因子搜索空间, 突破纯量价数据的限制
    # ════════════════════════════════════════════════════════════════════

    def get_valuation(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股日频估值指标 (PE/PB/PEG/市现率/市销率/总市值/流通市值).

        数据源: 东方财富 stock_value_em
        覆盖: 上市以来全部历史

        Returns:
            DataFrame with columns: close, pct_change, total_mv, float_mv,
            total_share, float_share, pe_ttm, pe_static, pb, peg, pcf, ps
            Index: DatetimeIndex
        """
        for attempt in range(1, self._max_retries + 1):
            self._throttle()
            try:
                df = self._ak.stock_value_em(symbol=symbol)
                if df is None or df.empty:
                    return pd.DataFrame()

                col_map = {
                    "数据日期": "date",
                    "当日收盘价": "close",
                    "当日涨跌幅": "pct_change",
                    "总市值": "total_mv",
                    "流通市值": "float_mv",
                    "总股本": "total_share",
                    "流通股本": "float_share",
                    "PE(TTM)": "pe_ttm",
                    "PE(静)": "pe_static",
                    "市净率": "pb",
                    "PEG值": "peg",
                    "市现率": "pcf",
                    "市销率": "ps",
                }
                df = df.rename(columns=col_map)
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date").sort_index()

                numeric = [c for c in col_map.values() if c != "date"]
                for c in numeric:
                    if c in df.columns:
                        df[c] = pd.to_numeric(df[c], errors="coerce")

                if start_date:
                    df = df[df.index >= pd.Timestamp(start_date)]
                if end_date:
                    df = df[df.index <= pd.Timestamp(end_date)]
                return df

            except Exception as e:
                if attempt < self._max_retries:
                    time.sleep(self._min_interval * attempt * 2)
                else:
                    logger.warning(f"AkShare valuation {symbol}: {e}")
                    return pd.DataFrame()

    def get_northbound_holding(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取个股北向资金持股历史.

        数据源: 东方财富 stock_hsgt_individual_em
        ⚠ 注意: 监管原因, 北向资金披露于 2024-08-16 后停止. 数据只到该日期.

        Returns:
            DataFrame with columns: close, pct_change, hold_shares, hold_mv,
            hold_pct, today_change_shares, today_change_mv, today_change_value
            Index: DatetimeIndex
        """
        for attempt in range(1, self._max_retries + 1):
            self._throttle()
            try:
                df = self._ak.stock_hsgt_individual_em(symbol=symbol)
                if df is None or df.empty:
                    return pd.DataFrame()

                col_map = {
                    "持股日期": "date",
                    "当日收盘价": "close",
                    "当日涨跌幅": "pct_change",
                    "持股数量": "hold_shares",
                    "持股市值": "hold_mv",
                    "持股数量占A股百分比": "hold_pct",
                    "今日增持股数": "today_change_shares",
                    "今日增持资金": "today_change_value",
                    "今日持股市值变化": "today_change_mv",
                }
                df = df.rename(columns=col_map)
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date").sort_index()

                numeric = [c for c in col_map.values() if c != "date"]
                for c in numeric:
                    if c in df.columns:
                        df[c] = pd.to_numeric(df[c], errors="coerce")

                if start_date:
                    df = df[df.index >= pd.Timestamp(start_date)]
                if end_date:
                    df = df[df.index <= pd.Timestamp(end_date)]
                return df

            except Exception as e:
                if attempt < self._max_retries:
                    time.sleep(self._min_interval * attempt * 2)
                else:
                    logger.warning(f"AkShare northbound {symbol}: {e}")
                    return pd.DataFrame()

    def get_margin_detail_by_date(self, date: str, exchange: str = "sse") -> pd.DataFrame:
        """获取某日全市场两融明细 (个股粒度).

        Args:
            date: "YYYYMMDD" format, e.g. "20240115"
            exchange: "sse" (沪市) or "szse" (深市)

        Returns:
            DataFrame with columns: symbol, name, fin_balance, fin_buy_amount,
            fin_repay_amount, sec_balance_vol, sec_sell_vol, sec_repay_vol
        """
        for attempt in range(1, self._max_retries + 1):
            self._throttle()
            try:
                if exchange == "sse":
                    df = self._ak.stock_margin_detail_sse(date=date)
                    col_map = {
                        "信用交易日期": "date",
                        "标的证券代码": "symbol",
                        "标的证券简称": "name",
                        "融资余额": "fin_balance",
                        "融资买入额": "fin_buy_amount",
                        "融资偿还额": "fin_repay_amount",
                        "融券余量": "sec_balance_vol",
                        "融券卖出量": "sec_sell_vol",
                        "融券偿还量": "sec_repay_vol",
                    }
                else:
                    df = self._ak.stock_margin_detail_szse(date=date)
                    col_map = {
                        "证券代码": "symbol",
                        "证券简称": "name",
                        "融资买入额": "fin_buy_amount",
                        "融资余额": "fin_balance",
                        "融券卖出量": "sec_sell_vol",
                        "融券余量": "sec_balance_vol",
                        "融资融券余额": "margin_balance",
                    }

                if df is None or df.empty:
                    return pd.DataFrame()

                df = df.rename(columns=col_map)
                if "symbol" in df.columns:
                    df["symbol"] = df["symbol"].astype(str).str.zfill(6)

                numeric = [v for v in col_map.values()
                           if v not in ("date", "symbol", "name")]
                for c in numeric:
                    if c in df.columns:
                        df[c] = pd.to_numeric(df[c], errors="coerce")

                return df

            except Exception as e:
                if attempt < self._max_retries:
                    time.sleep(self._min_interval * attempt * 2)
                else:
                    logger.warning(f"AkShare margin {date}/{exchange}: {e}")
                    return pd.DataFrame()

    def get_financial_indicators(
        self,
        symbol: str,
        start_year: str = "2020",
    ) -> pd.DataFrame:
        """获取个股季度财务指标 (ROE/EPS/毛利率/资产负债率 等).

        数据源: 新浪财经 stock_financial_analysis_indicator
        粒度: 季度报告期 (3/31, 6/30, 9/30, 12/31)

        Returns:
            DataFrame with 86 columns of financial indicators.
            Index: DatetimeIndex (报告期)
        """
        for attempt in range(1, self._max_retries + 1):
            self._throttle()
            try:
                df = self._ak.stock_financial_analysis_indicator(
                    symbol=symbol, start_year=start_year
                )
                if df is None or df.empty:
                    return pd.DataFrame()

                if "日期" in df.columns:
                    df["date"] = pd.to_datetime(df["日期"])
                    df = df.drop(columns=["日期"]).set_index("date").sort_index()

                return df

            except Exception as e:
                if attempt < self._max_retries:
                    time.sleep(self._min_interval * attempt * 2)
                else:
                    logger.warning(f"AkShare financial {symbol}: {e}")
                    return pd.DataFrame()
