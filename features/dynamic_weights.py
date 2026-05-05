"""动态权重调整"""

def get_dynamic_weights(regime):
    """根据市场环境返回最优权重（三维：rule / lgbm / quality）

    QualityScorer 仅在熊市激活（质量股防御性更强），
    牛市/震荡市中 quality=0 以避免拉低收益。
    """
    weights = {
        "bull":     {"rule": 0.35, "lgbm": 0.65, "quality": 0.00},
        "sideways": {"rule": 0.35, "lgbm": 0.65, "quality": 0.00},
        "bear":     {"rule": 0.30, "lgbm": 0.55, "quality": 0.15},
        "unknown":  {"rule": 0.35, "lgbm": 0.65, "quality": 0.00},
    }
    return weights.get(regime, weights["unknown"])
