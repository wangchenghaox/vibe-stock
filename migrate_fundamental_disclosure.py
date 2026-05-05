"""
为现有 fundamental 表数据填充 disclosure_date（披露日期）。

A股财报披露规则（保守取值）：
- 一季报 (report_date 月份=03) → 当年 04-30
- 半年报 (report_date 月份=06) → 当年 08-31
- 三季报 (report_date 月份=09) → 当年 10-31
- 年报   (report_date 月份=12) → 次年 04-30

回测/训练时，只有在 disclosure_date 之后的数据才是 point-in-time 可用的。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import sqlite3
import logging
import pandas as pd
from datetime import datetime
from data.cache import CacheManager

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def compute_disclosure_date(report_date: str) -> str:
    """根据财报报告期计算披露日期"""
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


def migrate():
    cache = CacheManager()
    db_path = cache.db_path

    with sqlite3.connect(db_path) as conn:
        # 检查 disclosure_date 列是否存在
        cursor = conn.execute("PRAGMA table_info(fundamental)")
        columns = [row[1] for row in cursor.fetchall()]
        if "disclosure_date" not in columns:
            conn.execute("ALTER TABLE fundamental ADD COLUMN disclosure_date TEXT")
            logger.info("Added disclosure_date column")

        # 加载需要迁移的数据（disclosure_date 为空的记录）
        df = pd.read_sql(
            "SELECT code, report_date FROM fundamental WHERE disclosure_date IS NULL",
            conn,
        )

    if len(df) == 0:
        logger.info("No records need migration. All rows already have disclosure_date.")
        return

    logger.info(f"Migrating {len(df)} records...")

    # 计算 disclosure_date
    df["disclosure_date"] = df["report_date"].apply(compute_disclosure_date)

    # 批量更新
    with sqlite3.connect(db_path) as conn:
        conn.execute("BEGIN")
        updated = 0
        for _, row in df.iterrows():
            conn.execute(
                "UPDATE fundamental SET disclosure_date = ? WHERE code = ? AND report_date = ?",
                (row["disclosure_date"], row["code"], row["report_date"]),
            )
            updated += 1
            if updated % 5000 == 0:
                logger.info(f"  Progress: {updated}/{len(df)}")
        conn.commit()

    logger.info(f"Migration completed: {updated} records updated")

    # 验证
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute("SELECT disclosure_date, COUNT(*) FROM fundamental GROUP BY disclosure_date ORDER BY COUNT(*) DESC LIMIT 10")
        logger.info("Top disclosure_date distribution:")
        for row in cursor.fetchall():
            logger.info(f"  {row[0]}: {row[1]} records")


if __name__ == "__main__":
    migrate()
