"""
A-share data client via BaoStock.

Fetches CSI300/CSI500 constituent stocks and daily OHLCV data.
No API key required. BaoStock uses TCP socket (not HTTP), so proxy-immune.
"""

import time
from typing import List, Optional

import pandas as pd
from loguru import logger


class AShareClient:
    """A-share market data client using BaoStock."""

    # BaoStock index query method mapping
    _INDEX_QUERY = {
        "000300": "query_hs300_stocks",
        "000905": "query_zz500_stocks",
    }

    def __init__(self, min_interval: float = 0.2):
        import baostock as bs
        self._bs = bs
        self._last_request_time = 0.0
        self._min_interval = min_interval
        self._logged_in = False

    def _ensure_login(self):
        if not self._logged_in:
            lg = self._bs.login()
            if lg.error_code != "0":
                raise RuntimeError(f"BaoStock login failed: {lg.error_msg}")
            self._logged_in = True
            logger.debug("BaoStock login OK")

    def logout(self):
        if self._logged_in:
            self._bs.logout()
            self._logged_in = False

    def get_index_constituents(self, index_code: str = "000300") -> List[str]:
        """Get constituent stock codes for an index.

        Args:
            index_code: "000300" (CSI300), "000905" (CSI500)

        Returns:
            List of 6-digit stock codes, e.g. ["600519", "000858", ...]
        """
        self._ensure_login()
        self._throttle()

        query_method = self._INDEX_QUERY.get(index_code)
        if query_method:
            rs = getattr(self._bs, query_method)()
        else:
            # Fallback: use general stock list, but for now only support 300/500
            logger.warning(f"Index {index_code} not directly supported, using CSI300")
            rs = self._bs.query_hs300_stocks()

        stocks = []
        while rs.error_code == "0" and rs.next():
            row = rs.get_row_data()
            # row format: [date, code, name], code like "sh.600519"
            code = row[1]  # e.g. "sh.600519"
            # Extract 6-digit code
            stocks.append(code.split(".")[1])

        logger.info(f"Index {index_code}: {len(stocks)} constituents")
        return stocks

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
        """
        self._ensure_login()
        self._throttle()

        # BaoStock code format: "sh.600519" or "sz.000001"
        bs_code = self._to_bs_code(symbol)

        # adjustflag: 1=后复权, 2=前复权, 3=不复权
        adj_map = {"qfq": "2", "hfq": "1", "": "3"}
        adjustflag = adj_map.get(adjust, "2")

        fields = "date,open,high,low,close,volume,amount,turn"

        try:
            rs = self._bs.query_history_k_data_plus(
                bs_code, fields,
                start_date=start_date, end_date=end_date,
                frequency="d", adjustflag=adjustflag,
            )

            if rs.error_code != "0":
                logger.warning(f"{symbol}: query error — {rs.error_msg}")
                return pd.DataFrame()

            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())

            if not rows:
                logger.debug(f"{symbol}: no data returned")
                return pd.DataFrame()

            df = pd.DataFrame(rows, columns=rs.fields)

        except Exception as e:
            logger.warning(f"{symbol}: fetch failed — {e}")
            return pd.DataFrame()

        # Convert types
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()

        col_map = {"turn": "turnover"}
        df = df.rename(columns=col_map)

        numeric_cols = ["open", "high", "low", "close", "volume", "amount", "turnover"]
        for c in numeric_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        # Drop rows where close is NaN or 0 (suspended stocks)
        df = df[df["close"].notna() & (df["close"] > 0)]

        return df

    def get_index_daily(
        self,
        index_code: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Fetch daily data for an index (benchmark)."""
        self._ensure_login()
        self._throttle()

        # Index codes in BaoStock
        bs_index_map = {
            "000300": "sh.000300",
            "000905": "sh.000905",
            "000852": "sh.000852",
            "000001": "sh.000001",  # 上证指数
        }
        bs_code = bs_index_map.get(index_code, f"sh.{index_code}")

        fields = "date,open,high,low,close,volume,amount"

        try:
            rs = self._bs.query_history_k_data_plus(
                bs_code, fields,
                start_date=start_date, end_date=end_date,
                frequency="d",
            )

            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())

            if not rows:
                return pd.DataFrame()

            df = pd.DataFrame(rows, columns=rs.fields)
        except Exception as e:
            logger.warning(f"Index {index_code}: fetch failed — {e}")
            return pd.DataFrame()

        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        for c in ["open", "high", "low", "close", "volume", "amount"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df

    @staticmethod
    def _to_bs_code(symbol: str) -> str:
        """Convert 6-digit code to BaoStock format: sh.XXXXXX or sz.XXXXXX."""
        if symbol.startswith(("6", "9")):
            return f"sh.{symbol}"
        else:
            return f"sz.{symbol}"

    def _throttle(self):
        elapsed = time.time() - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_time = time.time()
