"""
市场情绪特征

北向资金、融资余额趋势、涨跌比等市场整体情绪指标。
这些是截面级别的特征（所有股票共享），用于调整整体评分基准。
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

from data.cache import CacheManager

logger = logging.getLogger(__name__)


class MarketFeatures:
    """市场情绪特征计算器"""

    def compute(
        self,
        cache: CacheManager,
        as_of_date: Optional[str] = None,
    ) -> dict:
        """
        返回截止 as_of_date 的市场情绪特征字典。
        所有股票共享这组特征，用于调整评分基准。
        """
        end = as_of_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        start = (pd.to_datetime(end) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")

        sentiment_df = cache.load_market_sentiment(start_date=start, end_date=end)

        features = {}

        if sentiment_df is None or len(sentiment_df) == 0:
            return self._default_features()

        sentiment_df = sentiment_df.sort_values("trade_date")
        latest = sentiment_df.iloc[-1]

        # ------ 北向资金 ------
        if "northbound_net" in sentiment_df.columns:
            nb = pd.to_numeric(sentiment_df["northbound_net"], errors="coerce")
            latest_nb = nb.iloc[-1]
            ma5_nb = nb.tail(5).mean()

            features["northbound_net"] = latest_nb
            features["northbound_ma5"] = ma5_nb
            # 连续净买入天数（最多10天）
            inflow_streak = 0
            for v in nb.iloc[::-1]:
                if pd.isna(v):
                    break
                if v > 0:
                    inflow_streak += 1
                else:
                    break
            features["northbound_streak"] = min(inflow_streak, 10)
            # 情绪分：净买入为正，净卖出为负
            if not pd.isna(latest_nb):
                features["northbound_score"] = np.clip(latest_nb / 2e9, -3, 3)  # 20亿为基准
            else:
                features["northbound_score"] = 0.0
        else:
            features.update({
                "northbound_net": np.nan,
                "northbound_ma5": np.nan,
                "northbound_streak": 0,
                "northbound_score": 0.0,
            })

        # ------ 涨跌比 ------
        if "advance_decline" in sentiment_df.columns:
            ad = pd.to_numeric(sentiment_df["advance_decline"], errors="coerce")
            latest_ad = ad.iloc[-1]
            features["advance_decline"] = latest_ad
            # AD 分：>0.5 多头，<0.5 空头
            if not pd.isna(latest_ad):
                features["ad_score"] = np.clip((latest_ad - 0.5) * 6, -3, 3)
            else:
                features["ad_score"] = 0.0
        else:
            features["advance_decline"] = np.nan
            features["ad_score"] = 0.0

        # ------ 融资余额趋势 ------
        if "margin_balance" in sentiment_df.columns:
            mb = pd.to_numeric(sentiment_df["margin_balance"], errors="coerce").dropna()
            if len(mb) >= 5:
                mb_change_5d = (mb.iloc[-1] / mb.iloc[-5] - 1) if mb.iloc[-5] > 0 else 0
                features["margin_change_5d"] = mb_change_5d
                features["margin_score"] = np.clip(mb_change_5d * 20, -2, 2)
            else:
                features["margin_change_5d"] = np.nan
                features["margin_score"] = 0.0
        else:
            features["margin_change_5d"] = np.nan
            features["margin_score"] = 0.0

        # ------ 综合市场情绪分 ------
        nb_score = features.get("northbound_score", 0)
        ad_score = features.get("ad_score", 0)
        mg_score = features.get("margin_score", 0)
        features["market_sentiment_score"] = round(
            nb_score * 0.5 + ad_score * 0.3 + mg_score * 0.2, 2
        )

        return features

    @staticmethod
    def _default_features() -> dict:
        return {
            "northbound_net": np.nan,
            "northbound_ma5": np.nan,
            "northbound_streak": 0,
            "northbound_score": 0.0,
            "advance_decline": np.nan,
            "ad_score": 0.0,
            "margin_change_5d": np.nan,
            "margin_score": 0.0,
            "market_sentiment_score": 0.0,
        }


def compute_market_features(
    cache: CacheManager,
    as_of_date: Optional[str] = None,
) -> dict:
    """计算市场情绪特征"""
    return MarketFeatures().compute(cache, as_of_date)
