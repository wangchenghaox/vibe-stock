"""XGBoost评分器"""
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from scoring.base import BaseScorer

logger = logging.getLogger(__name__)

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    logger.warning("xgboost not installed")

_MODEL_DIR = Path(__file__).parent / "models"

FEATURE_COLUMNS = [
    "close_vs_ma5", "close_vs_ma20", "close_vs_ma60", "close_vs_ma120",
    "ma_bull_count", "golden_cross", "death_cross",
    "rsi", "macd_hist", "bb_position",
    "volume_ratio", "volume_surge", "price_volume_signal",
    "mom_5d", "mom_10d", "mom_20d", "mom_60d",
    "volatility_20d", "turnover",
    "atr_14d", "atr_pct", "relative_strength",
    "pe_score", "pb_score", "roe_score", "growth_score",
    "peg", "peg_score",
    # 增强特征
    "mom_3d", "mom_7d", "mom_14d", "mom_30d",
    "acceleration_5d", "vol_ratio", "price_position_60d",
    "volume_trend", "amplitude_20d", "trend_strength",
]

class XGBoostScorer(BaseScorer):
    def __init__(self):
        if not HAS_XGB:
            raise ImportError("xgboost required")

        models = sorted(_MODEL_DIR.glob("xgb_*.json"))
        if not models:
            raise FileNotFoundError(f"No XGBoost models in {_MODEL_DIR}")

        self.model = xgb.Booster()
        self.model.load_model(str(models[-1]))
        logger.info(f"XGBoost model loaded: {models[-1].name}")

    def score(self, features: pd.DataFrame) -> pd.Series:
        X = features[FEATURE_COLUMNS].fillna(0)
        dmatrix = xgb.DMatrix(X)
        probs = self.model.predict(dmatrix)
        scores = (probs - 0.5) * 20
        return pd.Series(scores, index=features.index).clip(-10, 10)
