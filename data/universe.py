"""
全市场股票池管理 + 分层过滤

分三层逐步缩小股票池，减少后续计算量。
"""
import logging
from datetime import date, timedelta
from typing import Optional

import pandas as pd

from config import get_config
from data.cache import CacheManager
from data.fetcher import DataFetcher

logger = logging.getLogger(__name__)


class UniverseManager:
    """全市场股票池管理器"""

    def __init__(self, cache: Optional[CacheManager] = None):
        self.cache = cache or CacheManager()
        self.fetcher = DataFetcher(self.cache)
        self.cfg = get_config()["universe"]

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    def get_universe(
        self,
        as_of_date: Optional[str] = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        返回经过三层过滤后的股票池。
        as_of_date: 用于回测，基于历史数据过滤（格式 YYYY-MM-DD）
        返回 DataFrame: code, name, market, industry, list_date
        """
        if as_of_date is None:
            as_of_date = date.today().strftime("%Y-%m-%d")

        # 加载股票列表
        stock_df = self.cache.load_stock_list()
        if stock_df is None or force_refresh:
            stock_df = self.fetcher.fetch_stock_list()

        logger.info(f"Total stocks: {len(stock_df)}")

        # 第一层：硬过滤
        stock_df = self._filter_layer1(stock_df, as_of_date)
        logger.info(f"After layer 1 (hard filter): {len(stock_df)}")

        # 第二层：基本面初筛
        fund_df = self.cache.load_fundamental(as_of_date=as_of_date)
        if fund_df is not None and len(fund_df) > 0:
            stock_df = self._filter_layer2(stock_df, fund_df)
            logger.info(f"After layer 2 (fundamental filter): {len(stock_df)}")

        # 第三层：技术趋势初筛
        stock_df = self._filter_layer3(stock_df, as_of_date)
        logger.info(f"After layer 3 (trend filter): {len(stock_df)}")

        return stock_df

    # ------------------------------------------------------------------
    # 第一层：硬过滤（无需历史数据）
    # ------------------------------------------------------------------

    def _filter_layer1(self, df: pd.DataFrame, as_of_date: str) -> pd.DataFrame:
        """
        排除：ST、代码特征过滤（B股/优先股等）、上市时间过短
        """
        min_list_days = self.cfg["min_list_days"]

        # 排除ST（股票名称包含ST）
        if self.cfg["exclude_st"] and "name" in df.columns:
            df = df[~df["name"].str.contains("ST|退", na=False)]

        # 排除B股（股票代码900xxx）
        df = df[~df["code"].str.startswith("9")]

        # 排除北交所（流动性差）
        df = df[~df["code"].str.startswith("4")]
        df = df[~df["code"].str.startswith("8")]

        # 上市时间过滤
        if "list_date" in df.columns and df["list_date"].str.len().max() > 4:
            cutoff = (
                pd.to_datetime(as_of_date) - timedelta(days=min_list_days)
            ).strftime("%Y%m%d")
            df = df[
                (df["list_date"] == "") |
                (df["list_date"] <= cutoff)
            ]

        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # 第二层：基本面初筛
    # ------------------------------------------------------------------

    def _filter_layer2(
        self, stock_df: pd.DataFrame, fund_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        仅保留市值过滤（PE过滤已移除）。
        
        原因：在 point-in-time 条件下，PE 数据经常缺失（财报未披露），
        导致高 PE 股票因数据缺失而被错误保留。将估值判断交给评分层处理。
        """
        min_cap = self.cfg["min_market_cap"]

        merged = stock_df.merge(
            fund_df[["code", "market_cap"]],
            on="code",
            how="left",
        )

        # 市值过小
        cap_mask = (
            merged["market_cap"].isna() |
            (merged["market_cap"] >= min_cap)
        )
        merged = merged[cap_mask]

        return merged[stock_df.columns].reset_index(drop=True)

    # ------------------------------------------------------------------
    # 第三层：技术趋势初筛（长期下降趋势排除）
    # ------------------------------------------------------------------

    def _filter_layer3(
        self, stock_df: pd.DataFrame, as_of_date: str
    ) -> pd.DataFrame:
        """
        排除过去60日 MA20 持续低于 MA60 的股票（长期下降趋势）。
        同时过滤股价过低的股票。
        数据不足则保留（给评分层判断）。
        """
        keep_codes = []
        min_price = self.cfg.get("min_price", 0)
        start_dt = (
            pd.to_datetime(as_of_date) - timedelta(days=180)
        ).strftime("%Y-%m-%d")

        for code in stock_df["code"]:
            df = self.cache.load_daily(code, start_date=start_dt, end_date=as_of_date)
            if df is None or len(df) < 60:
                keep_codes.append(code)   # 数据不足，保留
                continue

            df = df.sort_values("trade_date").tail(60)
            close = df["close"].values

            if len(close) < 40:
                keep_codes.append(code)
                continue

            # 过滤低价股
            latest_price = close[-1]
            if min_price > 0 and latest_price < min_price:
                continue

            ma20 = pd.Series(close).rolling(20).mean()
            ma60 = pd.Series(close).rolling(60).mean()

            # 最近60日内，MA20 超过 MA60 的比例 > 20% 则保留
            valid = ma20.notna() & ma60.notna()
            if valid.sum() == 0:
                keep_codes.append(code)
                continue

            ratio_above = (ma20[valid] > ma60[valid]).mean()
            if ratio_above > 0.20:
                keep_codes.append(code)

        return stock_df[stock_df["code"].isin(keep_codes)].reset_index(drop=True)

    # ------------------------------------------------------------------
    # 流动性过滤（在精细分析前调用）
    # ------------------------------------------------------------------

    def filter_by_liquidity(
        self,
        codes: list[str],
        as_of_date: str,
        lookback_days: int = 10,
    ) -> list[str]:
        """
        过滤流动性不足的股票（10日均成交额 < 配置下限）。
        在第三层之后、精细评分之前调用。
        """
        min_amount = self.cfg["min_avg_volume_10d"]
        start_dt = (
            pd.to_datetime(as_of_date) - timedelta(days=lookback_days * 2)
        ).strftime("%Y-%m-%d")

        liquid_codes = []
        for code in codes:
            df = self.cache.load_daily(code, start_date=start_dt, end_date=as_of_date)
            if df is None or len(df) == 0:
                continue
            avg_amount = df["amount"].tail(lookback_days).mean()
            if avg_amount >= min_amount:
                liquid_codes.append(code)

        return liquid_codes
