"""
评分层工厂 — 根据配置创建评分器
"""
import logging

from config import get_config
from scoring.base import BaseScorer, EnsembleScorer
from scoring.rule_based import RuleBasedScorer
from scoring.lgbm_scorer import LGBMScorer
from scoring.quality_scorer import QualityScorer

logger = logging.getLogger(__name__)


def create_scorer(weights=None) -> BaseScorer:
    """
    根据 config.yaml 中 scoring.mode 创建对应评分器。

    mode:
        rule     → RuleBasedScorer
        lgbm     → LGBMScorer
        ensemble → EnsembleScorer(rule + lgbm)

    weights: 可选，覆盖 config 中的 ensemble_weights（用于动态权重）
    """
    cfg = get_config()["scoring"]
    mode = cfg.get("mode", "rule")

    if mode == "rule":
        logger.info("Using RuleBasedScorer")
        return RuleBasedScorer()

    elif mode == "lgbm":
        scorer = LGBMScorer()
        if not scorer.is_ready():
            logger.warning("LightGBM model not ready, falling back to RuleBasedScorer")
            return RuleBasedScorer()
        return scorer

    elif mode == "ensemble":
        if weights is None:
            weights = cfg.get("ensemble_weights", {"rule": 0.35, "lgbm": 0.50, "quality": 0.15})
        rule_w = weights.get("rule", 0.35)
        lgbm_w = weights.get("lgbm", 0.50)
        quality_w = weights.get("quality", 0.15)

        lgbm = LGBMScorer()
        quality = QualityScorer()

        if lgbm.is_ready():
            logger.info(f"Using EnsembleScorer (rule×{rule_w}, lgbm×{lgbm_w}, quality×{quality_w})")
            return EnsembleScorer([
                (RuleBasedScorer(), rule_w),
                (lgbm, lgbm_w),
                (quality, quality_w),
            ])
        else:
            logger.warning("LightGBM not ready, falling back to Rule+Quality ensemble")
            return EnsembleScorer([
                (RuleBasedScorer(), rule_w),
                (quality, quality_w),
            ])

    else:
        raise ValueError(f"Unknown scoring mode: {mode}")
