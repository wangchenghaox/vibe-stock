"""增量更新baostock数据"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import baostock as bs
import pandas as pd
from datetime import datetime, timedelta
from data.cache import CacheManager
from tqdm import tqdm

def get_last_trade_date(code, cache):
    """获取本地最后交易日"""
    df = cache.load_daily(code)
    if df is None or len(df) == 0:
        return "2023-01-01"
    return df['trade_date'].max()

def update_daily_incremental():
    """增量更新日线数据"""
    bs.login()
    cache = CacheManager()
    codes = cache.get_cached_codes()

    updated = 0
    for code in tqdm(codes, desc="增量更新"):
        last_date = get_last_trade_date(code, cache)
        start_date = (pd.to_datetime(last_date) + timedelta(days=1)).strftime("%Y-%m-%d")

        rs = bs.query_history_k_data_plus(
            code, "date,open,high,low,close,volume,amount,turn",
            start_date=start_date, frequency="d", adjustflag="2"
        )

        data = []
        while (rs.error_code == '0') & rs.next():
            data.append(rs.get_row_data())

        if data:
            new_df = pd.DataFrame(data, columns=rs.fields)
            new_df.columns = ['trade_date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'turnover']
            for col in ['open', 'high', 'low', 'close', 'volume', 'amount', 'turnover']:
                new_df[col] = pd.to_numeric(new_df[col], errors='coerce')

            old_df = cache.load_daily(code)
            if old_df is not None:
                merged = pd.concat([old_df, new_df]).drop_duplicates(subset=['trade_date'])
                cache.save_daily(code, merged)
            else:
                cache.save_daily(code, new_df)
            updated += 1

    bs.logout()
    print(f"更新完成: {updated}/{len(codes)}只股票")

if __name__ == "__main__":
    update_daily_incremental()
