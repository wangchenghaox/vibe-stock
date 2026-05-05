"""数据质量监控"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from data.cache import CacheManager
import pandas as pd
from datetime import datetime, timedelta

def check_data_quality():
    cache = CacheManager()
    codes = cache.get_cached_codes()

    issues = []
    today = datetime.now().date()
    expected_last_date = today - timedelta(days=3)

    for code in codes:
        df = cache.load_daily(code)
        if df is None or len(df) == 0:
            issues.append(f"{code}: 无数据")
            continue

        last_date = pd.to_datetime(df['trade_date'].max()).date()
        if last_date < expected_last_date:
            issues.append(f"{code}: 数据过期 (最后日期: {last_date})")

        if df['close'].isna().sum() > 0:
            issues.append(f"{code}: 存在空值")

    if issues:
        print(f"发现{len(issues)}个数据质量问题:")
        for issue in issues[:20]:
            print(f"  - {issue}")
    else:
        print("数据质量检查通过")

    return len(issues)

if __name__ == "__main__":
    check_data_quality()
