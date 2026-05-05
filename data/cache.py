"""
数据层缓存管理 — SQLite + Parquet 双层存储

SQLite: 存储元数据、股票列表、财务数据（结构化查询）
Parquet: 存储日线行情（时序数据，列式压缩，读取快）
"""
import sqlite3
import logging
import threading
from pathlib import Path
from datetime import date, datetime
from typing import Optional

import pandas as pd

from config import get_config

logger = logging.getLogger(__name__)


class CacheManager:
    """本地数据缓存管理器"""

    def __init__(self):
        cfg = get_config()
        self.db_path = Path(cfg["data"]["db_path"])
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.parquet_dir = self.db_path.parent / "parquet"
        self.parquet_dir.mkdir(exist_ok=True)
        self._init_db()
        self._daily_cache: dict[str, pd.DataFrame] = {}  # code -> 完整日线 DataFrame
        self._daily_cache_lock = threading.Lock()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS stock_list (
                    code        TEXT PRIMARY KEY,
                    name        TEXT,
                    market      TEXT,
                    industry    TEXT,
                    list_date   TEXT,
                    updated_at  TEXT
                );

                CREATE TABLE IF NOT EXISTS daily_meta (
                    code        TEXT,
                    trade_date  TEXT,
                    PRIMARY KEY (code, trade_date)
                );

                CREATE TABLE IF NOT EXISTS fundamental (
                    code            TEXT,
                    report_date     TEXT,
                    disclosure_date TEXT,
                    pe_ttm          REAL,
                    pb              REAL,
                    ps_ttm          REAL,
                    roe             REAL,
                    net_profit_yoy  REAL,
                    revenue_yoy     REAL,
                    market_cap      REAL,
                    updated_at      TEXT,
                    PRIMARY KEY (code, report_date)
                );

                CREATE TABLE IF NOT EXISTS market_sentiment (
                    trade_date          TEXT PRIMARY KEY,
                    northbound_net      REAL,
                    margin_balance      REAL,
                    advance_decline     REAL,
                    updated_at          TEXT
                );
            """)
            # 兼容旧表：如果 disclosure_date 列不存在则添加
            cursor = conn.execute("PRAGMA table_info(fundamental)")
            columns = [row[1] for row in cursor.fetchall()]
            if "disclosure_date" not in columns:
                conn.execute("ALTER TABLE fundamental ADD COLUMN disclosure_date TEXT")
                logger.info("Added disclosure_date column to fundamental table")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    # ------------------------------------------------------------------
    # 股票列表
    # ------------------------------------------------------------------

    def save_stock_list(self, df: pd.DataFrame):
        """保存全市场股票列表"""
        now = datetime.now().isoformat()
        df = df.copy()
        df["updated_at"] = now
        with self._conn() as conn:
            df.to_sql("stock_list", conn, if_exists="replace", index=False)
        logger.info(f"Stock list saved: {len(df)} stocks")

    def load_stock_list(self) -> Optional[pd.DataFrame]:
        with self._conn() as conn:
            try:
                df = pd.read_sql("SELECT * FROM stock_list", conn)
                return df if len(df) > 0 else None
            except Exception:
                return None

    # ------------------------------------------------------------------
    # 日线行情 (Parquet 存储)
    # ------------------------------------------------------------------

    def _parquet_path(self, code: str) -> Path:
        return self.parquet_dir / f"{code}.parquet"

    def save_daily(self, code: str, df: pd.DataFrame):
        """保存/追加日线数据（增量合并）"""
        path = self._parquet_path(code)
        if path.exists():
            existing = pd.read_parquet(path)
            df = pd.concat([existing, df]).drop_duplicates(
                subset=["trade_date"]
            ).sort_values("trade_date")
        df.to_parquet(path, index=False)

    def load_daily(
        self,
        code: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        path = self._parquet_path(code)
        if not path.exists():
            return None
        # 实例级缓存：每只股票只读取一次 parquet，后续为内存过滤
        with self._daily_cache_lock:
            if code not in self._daily_cache:
                self._daily_cache[code] = pd.read_parquet(path)
            df = self._daily_cache[code].copy()
        if start_date:
            df = df[df["trade_date"] >= start_date]
        if end_date:
            df = df[df["trade_date"] <= end_date]
        return df if len(df) > 0 else None

    def get_latest_trade_date(self, code: str) -> Optional[str]:
        path = self._parquet_path(code)
        if not path.exists():
            return None
        df = pd.read_parquet(path, columns=["trade_date"])
        return df["trade_date"].max() if len(df) > 0 else None

    def get_cached_codes(self) -> list[str]:
        """返回本地已有日线缓存的股票代码列表"""
        return [p.stem for p in self.parquet_dir.glob("*.parquet")]

    # ------------------------------------------------------------------
    # 基本面数据
    # ------------------------------------------------------------------

    def save_fundamental(self, df: pd.DataFrame):
        now = datetime.now().isoformat()
        df = df.copy()
        df["updated_at"] = now
        with self._conn() as conn:
            df.to_sql("fundamental", conn, if_exists="replace", index=False)

    def load_fundamental(self, as_of_date: Optional[str] = None) -> pd.DataFrame:
        """
        加载最新一期基本面数据（每只股票取最近一条）
        as_of_date: 仅用于回测/训练，加载在该日期时**已披露**的最新数据
        使用 disclosure_date（披露日期）过滤，避免前瞻偏差。
        如果 disclosure_date 为空，则退回到 report_date。
        """
        with self._conn() as conn:
            if as_of_date:
                # 优先使用 disclosure_date（披露日期）过滤
                # disclosure_date 为空时退回到 report_date（兼容旧数据）
                query = f"""
                    SELECT * FROM fundamental
                    WHERE COALESCE(disclosure_date, report_date) <= '{as_of_date}'
                """
            else:
                query = "SELECT * FROM fundamental"
            df = pd.read_sql(query, conn)

        if len(df) == 0:
            return df

        # 每只股票取已披露的最新一期
        df = (
            df.sort_values("report_date")
            .groupby("code")
            .last()
            .reset_index()
        )
        return df

    # ------------------------------------------------------------------
    # 市场情绪数据
    # ------------------------------------------------------------------

    def save_market_sentiment(self, df: pd.DataFrame):
        now = datetime.now().isoformat()
        df = df.copy()
        df["updated_at"] = now
        with self._conn() as conn:
            df.to_sql("market_sentiment", conn, if_exists="replace", index=False)

    def load_market_sentiment(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        with self._conn() as conn:
            conditions = []
            if start_date:
                conditions.append(f"trade_date >= '{start_date}'")
            if end_date:
                conditions.append(f"trade_date <= '{end_date}'")
            where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
            df = pd.read_sql(
                f"SELECT * FROM market_sentiment {where} ORDER BY trade_date",
                conn,
            )
        return df
