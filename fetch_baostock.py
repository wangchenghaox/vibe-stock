"""使用baostock获取股票数据和基本面"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import baostock as bs
import pandas as pd
from tqdm import tqdm
from data.cache import CacheManager

def fetch_stock_list():
    """获取股票列表"""
    rs = bs.query_all_stock(day="2025-12-31")
    stocks = []
    while (rs.error_code == '0') & rs.next():
        stocks.append(rs.get_row_data())
    df = pd.DataFrame(stocks, columns=rs.fields)
    # 过滤：只要上市状态的A股（sh/sz开头）
    return df[(df['tradeStatus'] == '1') & (df['code'].str.match(r'^(sh|sz)\.\d+$'))]

def fetch_daily(code, start_date="2023-01-01"):
    """获取日线数据"""
    rs = bs.query_history_k_data_plus(
        code, "date,open,high,low,close,volume,amount,turn",
        start_date=start_date, frequency="d", adjustflag="2"
    )
    data = []
    while (rs.error_code == '0') & rs.next():
        data.append(rs.get_row_data())
    if not data:
        return None
    df = pd.DataFrame(data, columns=rs.fields)
    df.columns = ['trade_date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'turnover']
    for col in ['open', 'high', 'low', 'close', 'volume', 'amount', 'turnover']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

def fetch_fundamental(code):
    """获取基本面"""
    rs = bs.query_profit_data(code, year=2024, quarter=4)
    data = []
    while (rs.error_code == '0') & rs.next():
        data.append(rs.get_row_data())
    if not data:
        return None
    return dict(zip(rs.fields, data[0]))

# 主流程
bs.login()
cache = CacheManager()

# 1. 获取股票列表
print("获取股票列表...")
stocks = fetch_stock_list()
print(f"共{len(stocks)}只股票")

# 2. 获取日线数据
print("\n下载日线数据...")
for _, row in tqdm(stocks.iterrows(), total=len(stocks), desc="日线"):
    code = row['code']
    df = fetch_daily(code)
    if df is not None and len(df) > 0:
        cache.save_daily(code, df)

# 3. 获取基本面
print("\n获取基本面...")
fund_rows = []
for _, row in tqdm(stocks.iterrows(), total=len(stocks), desc="基本面"):
    code = row['code']
    fund = fetch_fundamental(code)
    if fund:
        fund_rows.append({
            'code': code.replace('sh.', '').replace('sz.', ''),
            'report_date': fund.get('statDate', ''),
            'roe': float(fund.get('roeAvg', 0) or 0),
            'net_profit_yoy': 0,  # baostock无此字段
            'pe_ttm': 0,
            'pb': 0,
            'market_cap': 0,
        })

if fund_rows:
    cache.save_fundamental(pd.DataFrame(fund_rows))
    print(f"保存{len(fund_rows)}条基本面")

bs.logout()
print("完成！")
