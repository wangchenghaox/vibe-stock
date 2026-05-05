"""
基本面特征

从缓存中加载估值和盈利指标，计算相对估值（行业PE分位）等特征。
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

from data.cache import CacheManager

logger = logging.getLogger(__name__)


class FundamentalFeatures:
    """基本面特征计算器"""

    def compute(
        self,
        codes: list[str],
        cache: CacheManager,
        as_of_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        返回基本面特征 DataFrame，index=code。
        """
        fund_df = cache.load_fundamental(as_of_date=as_of_date)
        if fund_df is None or len(fund_df) == 0:
            logger.warning("No fundamental data in cache")
            return pd.DataFrame(index=codes)

        fund_df = fund_df[fund_df["code"].isin(codes)].set_index("code")

        # 行业相对估值（PE 在行业内的分位数，越低越便宜）
        if "pe_ttm" in fund_df.columns and "industry" in fund_df.columns:
            fund_df["pe_industry_rank"] = fund_df.groupby("industry")["pe_ttm"].rank(pct=True)
        else:
            fund_df["pe_industry_rank"] = np.nan

        # 盈利能力评分（ROE > 15% 高质量）
        if "roe" in fund_df.columns:
            fund_df["roe_score"] = pd.cut(
                fund_df["roe"],
                bins=[-np.inf, 0, 5, 10, 15, 25, np.inf],
                labels=[-2, -1, 0, 1, 2, 3],
            ).astype(float)
        else:
            fund_df["roe_score"] = np.nan

        # 净利润增速评分
        if "net_profit_yoy" in fund_df.columns:
            fund_df["growth_score"] = pd.cut(
                fund_df["net_profit_yoy"],
                bins=[-np.inf, -50, -20, 0, 20, 50, np.inf],
                labels=[-3, -2, -1, 0, 1, 2],
            ).astype(float)
        else:
            fund_df["growth_score"] = np.nan

        # PE 估值评分（负PE不打分，正PE越低越好）
        if "pe_ttm" in fund_df.columns:
            pe = fund_df["pe_ttm"].copy()
            # 清理极端值：|PE| > 500 视为异常，不参与评分
            pe = pe.where(pe.abs() <= 500)
            conditions = [
                pe <= 0,        # 亏损
                pe <= 15,       # 低估
                pe <= 30,       # 合理
                pe <= 50,       # 偏高
                pe <= 100,      # 高估
                pe > 100,       # 严重高估
            ]
            choices = [0, 2, 1, 0, -1, -2]
            fund_df["pe_score"] = np.select(conditions, choices, default=0)
        else:
            fund_df["pe_score"] = np.nan

        # PB 评分
        if "pb" in fund_df.columns:
            pb = fund_df["pb"]
            fund_df["pb_score"] = np.select(
                [pb <= 0, pb <= 1, pb <= 2, pb <= 4, pb > 4],
                [0, 2, 1, 0, -1],
                default=0,
            )
        else:
            fund_df["pb_score"] = np.nan

        # PEG = PE / 净利润增速
        if "pe_ttm" in fund_df.columns and "net_profit_yoy" in fund_df.columns:
            pe = fund_df["pe_ttm"]
            growth = fund_df["net_profit_yoy"]
            valid = (pe > 0) & (growth > 0)
            fund_df["peg"] = np.nan
            fund_df.loc[valid, "peg"] = pe[valid] / growth[valid]
            fund_df["peg_score"] = np.select(
                [fund_df["peg"] < 0.5, fund_df["peg"] < 1, fund_df["peg"] < 2, fund_df["peg"] >= 2],
                [2, 1, 0, -1],
                default=0
            )
        else:
            fund_df["peg"] = np.nan
            fund_df["peg_score"] = np.nan

        feature_cols = [
            "pe_ttm", "pb", "roe", "net_profit_yoy", "market_cap",
            "pe_industry_rank", "roe_score", "growth_score", "pe_score", "pb_score",
            "peg", "peg_score",
        ]
        available = [c for c in feature_cols if c in fund_df.columns]
        return fund_df[available]


def compute_fundamental_features(
    codes: list[str],
    cache: CacheManager,
    as_of_date: Optional[str] = None,
) -> pd.DataFrame:
    """批量计算基本面特征"""
    return FundamentalFeatures().compute(codes, cache, as_of_date)
