"""
改进的基本面数据获取脚本
- 增加重试机制
- 更长延迟避免限流
- 断点续传
- 自动计算披露日期(disclosure_date)避免前瞻偏差
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import time
import pandas as pd
import akshare as ak
from tqdm import tqdm
from data.cache import CacheManager

cache = CacheManager()
existing = cache.load_fundamental()
existing_codes = set(existing["code"].tolist()) if existing is not None else set()

codes = cache.get_cached_codes()
remaining = [c for c in codes if c not in existing_codes]

print(f"Total: {len(codes)}, Already fetched: {len(existing_codes)}, Remaining: {len(remaining)}")


def _compute_disclosure_date(report_date: str) -> str:
    """根据财报报告期计算披露日期"""
    dt = pd.to_datetime(report_date)
    year = dt.year
    month = dt.month
    if month == 3:
        return f"{year}-04-30"
    elif month == 6:
        return f"{year}-08-31"
    elif month == 9:
        return f"{year}-10-31"
    elif month == 12:
        return f"{year + 1}-04-30"
    else:
        from dateutil.relativedelta import relativedelta
        return (dt + relativedelta(months=4)).strftime("%Y-%m-%d")


def fetch_with_retry(code, max_retries=3):
    for attempt in range(max_retries):
        try:
            df = ak.stock_financial_analysis_indicator(
                symbol=code, start_year="2024"
            )
            if df is not None and len(df) > 0:
                return df.iloc[-1]
            return None
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # 指数退避
            else:
                return None


def safe_float(val):
    try:
        return float(str(val).replace("%", "").strip() or 0)
    except:
        return float("nan")


rows = []
for code in tqdm(remaining, desc="Fetching fundamentals"):
    latest = fetch_with_retry(code)
    if latest is None:
        continue

    report_date = str(latest.get("日期", ""))[:10]
    rows.append({
        "code": code,
        "report_date": report_date,
        "disclosure_date": _compute_disclosure_date(report_date),
        "roe": safe_float(latest.get("净资产收益率", 0)),
        "net_profit_yoy": safe_float(latest.get("净利润同比增长率", 0)),
        "pe_ttm": safe_float(latest.get("市盈率", 0)),
        "pb": safe_float(latest.get("市净率", 0)),
        "ps_ttm": safe_float(latest.get("市销率", 0)),
        "market_cap": safe_float(latest.get("总市值", 0)),
    })

    # 每100条保存一次
    if len(rows) >= 100:
        cache.save_fundamental(pd.DataFrame(rows))
        print(f"\nSaved {len(rows)} records")
        rows = []

    time.sleep(1.5)  # 更长延迟

if rows:
    cache.save_fundamental(pd.DataFrame(rows))
    print(f"Final save: {len(rows)} records")

print("Done!")
