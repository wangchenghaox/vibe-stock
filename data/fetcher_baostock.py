"""baostock数据获取器 - 更稳定的数据源"""
import logging
import time
from datetime import date, timedelta
from typing import Optional

import baostock as bs
import pandas as pd
from tqdm import tqdm

from data.cache import CacheManager

logger = logging.getLogger(__name__)

class BaostockFetcher:
    """baostock数据获取器"""

    def __init__(self, cache: Optional[CacheManager] = None):
        self.cache = cache or CacheManager()
        self.logged_in = False

    def _login(self):
        if not self.logged_in:
            bs.login()
            self.logged_in = True

    def _logout(self):
        if self.logged_in:
            bs.logout()
            self.logged_in = False

    def fetch_daily(self, code: str, start_date: Optional[str] = None) -> Optional[pd.DataFrame]:
        """获取单只股票日线数据"""
        self._login()

        if start_date is None:
            latest = self.cache.get_latest_trade_date(code)
            if latest:
                start_dt = pd.to_datetime(latest) + timedelta(days=1)
                start_date = start_dt.strftime("%Y-%m-%d")
            else:
                start_date = (date.today() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")

        end_date = date.today().strftime("%Y-%m-%d")

        # baostock格式: sh.600000 或 sz.000001
        bs_code = f"sh.{code}" if code.startswith("6") else f"sz.{code}"

        rs = bs.query_history_k_data_plus(
            bs_code,
            "date,open,high,low,close,volume,amount,adjustflag,turn,pctChg",
            start_date=start_date,
            end_date=end_date,
            frequency="d",
            adjustflag="2"  # 前复权
        )

        if rs.error_code != '0':
            logger.warning(f"Failed to fetch {code}: {rs.error_msg}")
            return None

        data = rs.get_data()
        if data is None or len(data) == 0:
            return None

        # 标准化列名
        df = pd.DataFrame({
            "trade_date": data["date"],
            "open": pd.to_numeric(data["open"], errors="coerce"),
            "high": pd.to_numeric(data["high"], errors="coerce"),
            "low": pd.to_numeric(data["low"], errors="coerce"),
            "close": pd.to_numeric(data["close"], errors="coerce"),
            "volume": pd.to_numeric(data["volume"], errors="coerce"),
            "amount": pd.to_numeric(data["amount"], errors="coerce"),
            "turnover": pd.to_numeric(data["turn"], errors="coerce"),
            "pct_change": pd.to_numeric(data["pctChg"], errors="coerce"),
            "code": code
        })

        self.cache.save_daily(code, df)
        return df

    def batch_fetch_daily(self, codes: list[str], batch_size: int = 100) -> dict[str, int]:
        """批量获取日线数据"""
        self._login()
        results = {}

        for i in range(0, len(codes), batch_size):
            batch = codes[i:i+batch_size]
            logger.info(f"Batch {i//batch_size + 1}/{(len(codes) + batch_size - 1)//batch_size}")

            for code in tqdm(batch, desc=f"Batch {i//batch_size + 1}"):
                df = self.fetch_daily(code)
                results[code] = len(df) if df is not None else 0
                time.sleep(0.1)

            if i + batch_size < len(codes):
                time.sleep(2)

        self._logout()
        success = sum(1 for v in results.values() if v > 0)
        logger.info(f"Complete: {success}/{len(codes)} succeeded")
        return results
