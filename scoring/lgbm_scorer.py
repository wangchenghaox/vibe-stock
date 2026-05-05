"""
LightGBM 评分器

使用训练好的 LightGBM 模型对股票评分。
模型输出为未来 N 日上涨概率，映射到 [-10, 10] 区间。
"""
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config import get_config
from scoring.base import BaseScorer

logger = logging.getLogger(__name__)

_MODEL_DIR = Path(__file__).parent / "models"


def _get_feature_columns() -> list[str]:
    """
    从配置读取 LGBM 模型输入特征列。
    可在 config.yaml 的 features.lgbm_columns 中动态增删。
    """
    cfg = get_config()
    cols = cfg.get("features", {}).get("lgbm_columns", [])
    if not cols:
        # 向后兼容：如果配置中未定义，使用默认列表
        cols = [
            "close_vs_ma5", "close_vs_ma20", "close_vs_ma60", "close_vs_ma120",
            "ma_bull_count", "golden_cross", "death_cross",
            "rsi", "macd_hist", "bb_position",
            "volume_ratio", "volume_surge", "price_volume_signal",
            "mom_5d", "mom_10d", "mom_20d", "mom_60d",
            "volatility_20d", "turnover",
            "pe_score", "pb_score", "roe_score", "growth_score",
        ]
    return cols


class LGBMScorer(BaseScorer):
    """
    LightGBM 评分器。

    模型输入: 从 config.yaml 的 features.lgbm_columns 读取
    模型输出: 未来 N 日上涨概率（0~1）
    映射规则: score = (prob - 0.5) * 20，范围 [-10, 10]
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        model_path: .txt 模型文件路径，None 则自动查找最新模型
        """
        self.model = None
        self.model_path = model_path
        self.feature_columns = _get_feature_columns()
        self._load_model()

    def _load_model(self):
        if self.model_path:
            path = Path(self.model_path)
        else:
            models = sorted(_MODEL_DIR.glob("lgbm_*.txt"))
            if not models:
                logger.warning("No LightGBM model found. Run train.py first.")
                return
            path = models[-1]

        try:
            import lightgbm as lgb
            self.model = lgb.Booster(model_file=str(path))
            # 尝试从模型读取特征名；若模型未保存特征名，回退到配置列
            try:
                model_features = self.model.feature_name()
                if model_features and len(model_features) > 0:
                    self.feature_columns = model_features
                    logger.info(f"Model features ({len(model_features)}): {model_features[:5]}...")
            except Exception:
                pass
            logger.info(f"LightGBM model loaded: {path.name} ({self.model.num_feature()} features)")
        except Exception as e:
            logger.error(f"Failed to load LightGBM model: {e}")
            self.model = None

    def is_ready(self) -> bool:
        return self.model is not None

    def score(self, features: pd.DataFrame) -> pd.Series:
        if not self.is_ready():
            logger.warning("LGBMScorer: model not loaded, returning empty scores")
            return pd.Series(dtype=float)

        # 提取可用特征列（从配置动态读取）
        available_cols = [c for c in self.feature_columns if c in features.columns]
        missing_cols = [c for c in self.feature_columns if c not in features.columns]
        if missing_cols:
            logger.debug(f"Missing features: {missing_cols}, filling with 0")

        X = features[available_cols].copy()
        for col in missing_cols:
            X[col] = 0.0

        X = X[self.feature_columns]  # 确保列顺序
        X = X.fillna(0.0)

        try:
            probs = self.model.predict(X.values)
        except Exception as e:
            logger.error(f"LightGBM inference failed: {e}")
            return pd.Series(dtype=float)

        scores = (probs - 0.5) * 20
        return self._clip(pd.Series(scores, index=features.index).round(2))

    def name(self) -> str:
        model_name = Path(self.model_path).stem if self.model_path else "latest"
        return f"LGBMScorer({model_name})"
