"""
获取全量历史基本面数据（2022-2025 季度数据）
- ROE、净利润增长率（来自 stock_financial_analysis_indicator）
- PE(TTM)、PB、总市值（来自 stock_value_em，按季度末匹配）
- 支持断点续传、错误重试
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import time
import sqlite3
import logging
from datetime import datetime

import pandas as pd
import akshare as ak
from tqdm import tqdm
from data.cache import CacheManager

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

CACHE_MANAGER = CacheManager()
DB_PATH = CACHE_MANAGER.db_path


def get_all_codes():
    """从 stock_list 表获取所有股票代码"""
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT code FROM stock_list", conn)
    return df["code"].tolist()


def _compute_disclosure_date(report_date: str) -> str:
    """根据财报报告期计算披露日期（A股披露规则）"""
    dt = pd.to_datetime(report_date)
    year = dt.year
    month = dt.month
    if month == 3:      # 一季报
        return f"{year}-04-30"
    elif month == 6:    # 半年报
        return f"{year}-08-31"
    elif month == 9:    # 三季报
        return f"{year}-10-31"
    elif month == 12:   # 年报
        return f"{year + 1}-04-30"
    else:
        # 非标准财报期，保守取报告期后4个月
        from dateutil.relativedelta import relativedelta
        return (dt + relativedelta(months=4)).strftime("%Y-%m-%d")


def fetch_financial_indicator(code: str, max_retries=3):
    """获取财务指标（ROE、净利润增长率）"""
    for attempt in range(max_retries):
        try:
            df = ak.stock_financial_analysis_indicator(symbol=code, start_year="2022")
            if df is None or len(df) == 0:
                return None
            # 提取需要的列
            result = pd.DataFrame({
                "code": code,
                "report_date": pd.to_datetime(df["日期"]).dt.strftime("%Y-%m-%d"),
                "roe": pd.to_numeric(df["净资产收益率(%)"], errors="coerce"),
                "net_profit_yoy": pd.to_numeric(df["净利润增长率(%)"], errors="coerce"),
            })
            # 只保留 2022-2025 年的数据
            result = result[result["report_date"].str[:4].astype(int).between(2022, 2025)]
            # 计算披露日期（避免前瞻偏差）
            result["disclosure_date"] = result["report_date"].apply(_compute_disclosure_date)
            return result.dropna(subset=["roe"])
        except Exception as e:
            logger.warning(f"财务数据获取失败 {code} (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    return None


def fetch_valuation(code: str, max_retries=3):
    """获取估值数据（PE、PB、总市值）"""
    for attempt in range(max_retries):
        try:
            df = ak.stock_value_em(symbol=code)
            if df is None or len(df) == 0:
                return None
            df = df.rename(columns={
                "数据日期": "date",
                "PE(TTM)": "pe_ttm",
                "市净率": "pb",
                "总市值": "market_cap",
            })
            df["date"] = pd.to_datetime(df["date"])
            df["pe_ttm"] = pd.to_numeric(df["pe_ttm"], errors="coerce")
            df["pb"] = pd.to_numeric(df["pb"], errors="coerce")
            df["market_cap"] = pd.to_numeric(df["market_cap"], errors="coerce")
            return df[["date", "pe_ttm", "pb", "market_cap"]].sort_values("date")
        except Exception as e:
            logger.warning(f"估值数据获取失败 {code} (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    return None


def merge_financial_and_valuation(fund_df, val_df):
    """将财务数据与估值数据按日期合并"""
    if fund_df is None or len(fund_df) == 0:
        return None
    if val_df is None or len(val_df) == 0:
        # 没有估值数据，只返回财务数据（PE/PB 为空）
        fund_df["pe_ttm"] = None
        fund_df["pb"] = None
        fund_df["market_cap"] = None
        return fund_df

    fund_df["report_date_dt"] = pd.to_datetime(fund_df["report_date"])
    merged = pd.merge_asof(
        fund_df.sort_values("report_date_dt"),
        val_df.sort_values("date"),
        left_on="report_date_dt",
        right_on="date",
        direction="backward",
    )
    merged = merged.drop(columns=["report_date_dt", "date"], errors="ignore")
    return merged


def save_progress(rows, mode="append"):
    """保存进度到 SQLite"""
    if not rows:
        return
    df = pd.DataFrame(rows)
    # 获取表的实际列名
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(fundamental)")
        table_cols = [row[1] for row in cursor.fetchall()]
    # 确保 DataFrame 包含所有需要的列
    for c in table_cols:
        if c not in df.columns:
            df[c] = None
    df = df[table_cols]
    df["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("fundamental", conn, if_exists=mode, index=False)
    logger.info(f"已保存 {len(df)} 条记录到 fundamental 表 (mode={mode})")


def main():
    codes = get_all_codes()
    logger.info(f"总股票数: {len(codes)}")

    # 检查已有数据
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(DISTINCT code) FROM fundamental")
        existing_codes_count = cursor.fetchone()[0]
        cursor.execute("SELECT code, MAX(report_date) FROM fundamental GROUP BY code")
        existing = {row[0]: row[1] for row in cursor.fetchall()}

    logger.info(f"已有基本面数据: {existing_codes_count} 只股票")

    # 如果已有数据不多，清空重新获取
    if existing_codes_count < 100:
        logger.info("清空 fundamental 表重新获取")
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("DELETE FROM fundamental")

    all_rows = []
    total = len(codes)
    success = 0
    fail = 0

    for i, code in enumerate(tqdm(codes, desc="获取基本面")):
        # 如果已有足够数据且是最新的，跳过
        if code in existing and existing[code] >= "2025-09-30":
            continue

        fund_df = fetch_financial_indicator(code)
        if fund_df is None or len(fund_df) == 0:
            fail += 1
            continue

        val_df = fetch_valuation(code)
        merged = merge_financial_and_valuation(fund_df, val_df)
        if merged is not None and len(merged) > 0:
            rows = merged.to_dict("records")
            all_rows.extend(rows)
            success += 1

        # 每 50 只股票保存一次
        if len(all_rows) >= 800:
            save_progress(all_rows, mode="append")
            all_rows = []

        # 延迟防止限流
        time.sleep(0.5)

    # 保存剩余数据
    if all_rows:
        save_progress(all_rows, mode="append")

    logger.info(f"完成！成功: {success}/{total}, 失败: {fail}/{total}")

    # 验证
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM fundamental")
        total_rows = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(DISTINCT code) FROM fundamental")
        total_codes = cursor.fetchone()[0]
        cursor.execute("SELECT report_date, COUNT(*) FROM fundamental GROUP BY report_date ORDER BY report_date")
        dates = cursor.fetchall()

    logger.info(f"fundamental 表总计: {total_rows} 条, {total_codes} 只股票")
    logger.info("各报告期数据量:")
    for d, c in dates:
        logger.info(f"  {d}: {c} 条")


if __name__ == "__main__":
    main()
