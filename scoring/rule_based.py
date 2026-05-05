"""
规则评分器

基于技术指标和基本面规则，对每只股票打分。
各维度分数加权合并，最终输出 [-10, 10] 的综合分。

配置驱动：评分维度、权重、阈值全部从 config.yaml 读取，
修改 config.yaml 的 scoring.rule_dimensions 即可调整策略，无需改代码。
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

from config import get_config
from scoring.base import BaseScorer

logger = logging.getLogger(__name__)


def _get_rule_dimensions() -> dict:
    """从配置读取评分维度配置"""
    cfg = get_config()
    dims = cfg.get("scoring", {}).get("rule_dimensions", {})
    if not dims:
        # 向后兼容：配置中未定义时使用默认值
        dims = {
            "trend": {"enabled": True, "weight": 0.35},
            "momentum": {"enabled": True, "weight": 0.20},
            "oscillator": {"enabled": True, "weight": 0.10},
            "volume_price": {"enabled": True, "weight": 0.15},
            "fundamental": {
                "enabled": True, "weight": 0.05,
                "indicators": {
                    "pe_score": {"enabled": True, "weight": 2.0},
                    "pb_score": {"enabled": True, "weight": 1.5},
                    "roe_score": {"enabled": True, "weight": 2.0},
                    "growth_score": {"enabled": True, "weight": 1.5},
                }
            },
        }
    return dims


class RuleBasedScorer(BaseScorer):
    """
    规则评分器（配置驱动）。

    评分维度、权重、阈值全部从 config.yaml 的 scoring.rule_dimensions 读取。
    新增/删除维度或修改权重，只需改配置，无需改代码。
    """

    def __init__(self):
        self.dimensions = _get_rule_dimensions()
        logger.info(f"RuleBasedScorer dimensions: {list(self.dimensions.keys())}")

    def score(self, features: pd.DataFrame) -> pd.Series:
        if len(features) == 0:
            return pd.Series(dtype=float)

        scores = pd.DataFrame(index=features.index)

        # 动态计算各维度得分（根据配置启用/禁用）
        dim_methods = {
            "trend": self._trend_score,
            "momentum": self._momentum_score,
            "oscillator": self._oscillator_score,
            "volume_price": self._volume_price_score,
            "fundamental": self._fundamental_score,
        }

        for dim_name, dim_cfg in self.dimensions.items():
            if not dim_cfg.get("enabled", True):
                continue
            method = dim_methods.get(dim_name)
            if method is None:
                logger.warning(f"Unknown dimension '{dim_name}', skipping")
                continue
            scores[dim_name] = method(features)

        # 加权合并（从配置读取权重）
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

        # 归一化：防止某些维度缺失导致分数偏低
        result = total.copy()
        has_scores = weight_sum > 0
        result[has_scores] = total[has_scores] / weight_sum[has_scores] * 10

        return self._clip(result.round(2))

    # ------------------------------------------------------------------
    # 各维度评分（保持与原来一致，但增加了配置灵活性）
    # ------------------------------------------------------------------

    def _trend_score(self, df: pd.DataFrame) -> pd.Series:
        """趋势得分 [-10, 10]"""
        score = pd.Series(0.0, index=df.index)

        if "ma_bull_count" in df.columns:
            score += (df["ma_bull_count"].fillna(1) - 1.5) * 4

        if "golden_cross" in df.columns:
            score += df["golden_cross"].fillna(0) * 3
        if "death_cross" in df.columns:
            score -= df["death_cross"].fillna(0) * 3

        if "macd_golden" in df.columns:
            score += (df["macd_golden"].fillna(0) * 2 - 1)

        if "close_vs_ma20" in df.columns:
            ma20_dev = df["close_vs_ma20"].fillna(0).clip(-0.3, 0.3)
            score += ma20_dev * 10

        return score.clip(-10, 10)

    def _momentum_score(self, df: pd.DataFrame) -> pd.Series:
        """动量得分 [-10, 10]"""
        score = pd.Series(0.0, index=df.index)

        momentum_weights = {"mom_5d": 0.2, "mom_10d": 0.3, "mom_20d": 0.3, "mom_60d": 0.2}
        for col, w in momentum_weights.items():
            if col in df.columns:
                mom = df[col].fillna(0).clip(-0.5, 0.5)
                score += mom * w * 20

        if "volatility_20d" in df.columns:
            vol = df["volatility_20d"].fillna(0.02)
            score -= (vol - 0.02).clip(0, 0.1) * 20

        return score.clip(-10, 10)

    def _oscillator_score(self, df: pd.DataFrame) -> pd.Series:
        """超买超卖得分 [-10, 10]"""
        score = pd.Series(0.0, index=df.index)

        if "rsi" in df.columns:
            rsi = df["rsi"].fillna(50)
            rsi_score = pd.Series(0.0, index=df.index)
            oversold = rsi < 40
            overbought = rsi > 60
            rsi_score[oversold] = (40 - rsi[oversold]) / 4
            rsi_score[overbought] = (60 - rsi[overbought]) / 4
            score += rsi_score.clip(-5, 5)

        if "bb_position" in df.columns:
            bb_pos = df["bb_position"].fillna(0.5)
            bb_score = -(bb_pos - 0.5) * 8
            score += bb_score.clip(-4, 4)

        return score.clip(-10, 10)

    def _volume_price_score(self, df: pd.DataFrame) -> pd.Series:
        """量价信号得分 [-10, 10]"""
        score = pd.Series(0.0, index=df.index)

        if "price_volume_signal" in df.columns:
            score += df["price_volume_signal"].fillna(0) * 4

        if "volume_surge" in df.columns:
            score += df["volume_surge"].fillna(0) * 2

        if "turnover" in df.columns:
            turnover = df["turnover"].fillna(2)
            optimal_turnover = 3.0
            score += (1 - (turnover - optimal_turnover).abs().clip(0, 5) / 5) * 2

        return score.clip(-10, 10)

    def _fundamental_score(self, df: pd.DataFrame) -> pd.Series:
        """基本面得分 [-10, 10]（配置驱动）"""
        score = pd.Series(0.0, index=df.index)
        weight_sum = pd.Series(0.0, index=df.index)

        dim_cfg = self.dimensions.get("fundamental", {})
        indicators = dim_cfg.get("indicators", {
            "pe_score": {"enabled": True, "weight": 2.0},
            "pb_score": {"enabled": True, "weight": 1.5},
            "roe_score": {"enabled": True, "weight": 2.0},
            "growth_score": {"enabled": True, "weight": 1.5},
        })

        for col, ind_cfg in indicators.items():
            if not ind_cfg.get("enabled", True):
                continue
            if col in df.columns:
                w = ind_cfg.get("weight", 1.0)
                score += df[col].fillna(0) * w
                weight_sum += w

        # 归一化到 [-10, 10]
        valid = weight_sum > 0
        result = score.copy()
        result[valid] = score[valid] / weight_sum[valid] * 10

        return result.clip(-10, 10)
