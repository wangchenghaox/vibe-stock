"""
评分层抽象接口

所有评分器的基类，定义统一的接口规范。
"""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseScorer(ABC):
    """
    评分器抽象基类。

    约定：
    - score() 输出值域为 [-10, 10]
    - NaN 表示无法评分（数据不足）
    - 正分看多，负分看空
    """

    @abstractmethod
    def score(self, features: pd.DataFrame) -> pd.Series:
        """
        参数:
            features: DataFrame，index=stock_code，columns=特征列

        返回:
            Series，index=stock_code，value ∈ [-10, 10]，NaN 表示跳过
        """

    def name(self) -> str:
        return self.__class__.__name__

    def _clip(self, series: pd.Series) -> pd.Series:
        """确保输出在 [-10, 10] 范围内"""
        return series.clip(-10, 10)


class EnsembleScorer(BaseScorer):
    """
    集成评分器：多个子评分器加权融合。

    用法:
        scorer = EnsembleScorer([
            (RuleBasedScorer(), 0.5),
            (LGBMScorer(model_path), 0.5),
        ])
    """

    def __init__(self, scorers: list[tuple[BaseScorer, float]]):
        if not scorers:
            raise ValueError("EnsembleScorer needs at least one scorer")
        self.scorers = scorers

    def score(self, features: pd.DataFrame) -> pd.Series:
        total_weight = sum(w for _, w in self.scorers)
        result: pd.Series = None

        for scorer, weight in self.scorers:
            try:
                s = scorer.score(features)
                s = s * (weight / total_weight)
                if result is None:
                    result = s
                else:
                    result = result.add(s, fill_value=0)
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning(
                    f"Scorer {scorer.name()} failed: {e}, skipping"
                )

        if result is None:
            return pd.Series(dtype=float)

        return self._clip(result)

    def name(self) -> str:
        parts = [f"{s.name()}×{w}" for s, w in self.scorers]
        return f"Ensemble({', '.join(parts)})"
