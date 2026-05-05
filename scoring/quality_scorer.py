"""
深度基本面评分器 (QualityScorer)

专注公司质量与估值吸引力，与技术面评分器形成互补。
输入全部为基本面特征，输出 [-10, 10]。

配置驱动：评分维度、权重、阈值从 config.yaml 的 scoring.quality_dimensions 读取。
"""
import logging

import numpy as np
import pandas as pd

from config import get_config
from scoring.base import BaseScorer

logger = logging.getLogger(__name__)


def _get_quality_dimensions() -> dict:
    """从配置读取 QualityScorer 维度配置"""
    cfg = get_config()
    dims = cfg.get("scoring", {}).get("quality_dimensions", {})
    if not dims:
        dims = {
            "profitability": {
                "enabled": True,
                "weight": 0.45,
                "indicators": {
                    "roe_score": {"enabled": True, "weight": 1.0},
                    "growth_score": {"enabled": True, "weight": 0.8},
                },
            },
            "valuation": {
                "enabled": True,
                "weight": 0.40,
                "indicators": {
                    "pe_score": {"enabled": True, "weight": 1.0},
                    "pb_score": {"enabled": True, "weight": 0.8},
                    "peg_score": {"enabled": True, "weight": 1.2},
                },
            },
            "quality_scale": {
                "enabled": True,
                "weight": 0.15,
                "indicators": {
                    "market_cap": {"enabled": True, "weight": 1.0},
                },
            },
        }
    return dims


class QualityScorer(BaseScorer):
    """
    深度基本面评分器。

    三个维度：
    1. profitability — 盈利能力（ROE、净利润增速）
    2. valuation — 估值吸引力（PE、PB、PEG）
    3. quality_scale — 规模中性（过大/过小均扣分，中等市值最优）
    """

    def __init__(self):
        self.dimensions = _get_quality_dimensions()
        logger.info(f"QualityScorer dimensions: {list(self.dimensions.keys())}")

    def score(self, features: pd.DataFrame) -> pd.Series:
        if len(features) == 0:
            return pd.Series(dtype=float)

        scores = pd.DataFrame(index=features.index)

        dim_methods = {
            "profitability": self._profitability_score,
            "valuation": self._valuation_score,
            "quality_scale": self._quality_scale_score,
        }

        for dim_name, dim_cfg in self.dimensions.items():
            if not dim_cfg.get("enabled", True):
                continue
            method = dim_methods.get(dim_name)
            if method is None:
                logger.warning(f"Unknown quality dimension '{dim_name}', skipping")
                continue
            scores[dim_name] = method(features, dim_cfg)

        # 加权平均（各维度已归一化到 [-5, 5]）
        total = pd.Series(0.0, index=features.index)
        weight_sum = pd.Series(0.0, index=features.index)

        for dim_name, dim_cfg in self.dimensions.items():
            if not dim_cfg.get("enabled", True):
                continue
            if dim_name not in scores.columns:
                continue
            weight = dim_cfg.get("weight", 0.0)
            s = scores[dim_name]
            valid = s.notna()
            total[valid] += s[valid] * weight
            weight_sum[valid] += weight

        # 加权平均后直接输出（不再额外乘以10）
        result = pd.Series(np.nan, index=features.index)
        has_scores = weight_sum > 0
        result[has_scores] = total[has_scores] / weight_sum[has_scores]

        return self._clip(result.round(2))

    # ------------------------------------------------------------------
    # 各维度评分（输出范围 [-5, 5]，便于后续加权）
    # ------------------------------------------------------------------

    def _profitability_score(self, df: pd.DataFrame, dim_cfg: dict) -> pd.Series:
        """盈利能力得分 [-5, 5]"""
        score = pd.Series(0.0, index=df.index)
        weight_sum = pd.Series(0.0, index=df.index)

        indicators = dim_cfg.get("indicators", {})

        for col, ind_cfg in indicators.items():
            if not ind_cfg.get("enabled", True):
                continue
            if col not in df.columns:
                continue
            w = ind_cfg.get("weight", 1.0)
            vals = df[col].fillna(0)
            score += vals * w
            weight_sum += w

        valid = weight_sum > 0
        result = pd.Series(np.nan, index=df.index)
        result[valid] = score[valid] / weight_sum[valid] * 1.5  # 缩放到 [-4.5, 4.5]
        return result.clip(-5, 5)

    def _valuation_score(self, df: pd.DataFrame, dim_cfg: dict) -> pd.Series:
        """估值吸引力得分 [-5, 5]"""
        score = pd.Series(0.0, index=df.index)
        weight_sum = pd.Series(0.0, index=df.index)

        indicators = dim_cfg.get("indicators", {})

        for col, ind_cfg in indicators.items():
            if not ind_cfg.get("enabled", True):
                continue
            if col not in df.columns:
                continue
            w = ind_cfg.get("weight", 1.0)
            vals = df[col].fillna(0)
            score += vals * w
            weight_sum += w

        valid = weight_sum > 0
        result = pd.Series(np.nan, index=df.index)
        result[valid] = score[valid] / weight_sum[valid] * 2.0  # 缩放到 [-4, 4]
        return result.clip(-5, 5)

    def _quality_scale_score(self, df: pd.DataFrame, dim_cfg: dict) -> pd.Series:
        """规模中性得分 [-5, 5] — 过大/过小均非最优"""
        score = pd.Series(np.nan, index=df.index)

        if "market_cap" not in df.columns:
            return score

        cap = df["market_cap"].fillna(0)
        # 规模中性：100-500亿为最优区间，偏离则扣分
        # 转换到 [-5, 5]：最优=2分，偏离越大越低
        conditions = [
            (cap >= 10_000_000_000) & (cap < 50_000_000_000),   # 100-500亿: 最优
            (cap >= 5_000_000_000) & (cap < 10_000_000_000),    # 50-100亿: 稍好
            (cap >= 50_000_000_000) & (cap < 200_000_000_000),  # 500-2000亿: 稍差
            cap >= 200_000_000_000,                             # >2000亿: 大蓝筹
            (cap > 0) & (cap < 5_000_000_000),                  # <50亿: 小盘
        ]
        choices = [2, 1, 0, -1, -2]
        score = np.select(conditions, choices, default=np.nan)

        return pd.Series(score, index=df.index).clip(-5, 5)

    def name(self) -> str:
        return "QualityScorer"
