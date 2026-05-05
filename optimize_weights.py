"""
快速测试不同Ensemble权重组合
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from backtest.engine import BacktestEngine
from config import get_config
import logging

logging.basicConfig(level=logging.WARNING)

weights_to_test = [
    (0.20, 0.80),
    (0.25, 0.75),
    (0.30, 0.70),
    (0.35, 0.65),  # 当前
    (0.40, 0.60),
    (0.45, 0.55),
    (0.50, 0.50),
]

results = []
for rule_w, lgbm_w in weights_to_test:
    cfg = get_config()
    cfg["scoring"]["ensemble_weights"]["rule"] = rule_w
    cfg["scoring"]["ensemble_weights"]["lgbm"] = lgbm_w

    engine = BacktestEngine(capital=200000)
    result = engine.run(start_date="2025-01-01", end_date="2025-12-31")
    metrics = result["metrics"]

    results.append({
        "rule": rule_w,
        "lgbm": lgbm_w,
        "return": metrics.get("total_return", 0),
        "sharpe": metrics.get("sharpe_ratio", 0),
        "max_dd": metrics.get("max_drawdown", 0),
    })
    print(f"rule={rule_w:.2f}, lgbm={lgbm_w:.2f} → 收益{metrics.get('total_return', 0):.2%}, Sharpe={metrics.get('sharpe_ratio', 0):.3f}")

best = max(results, key=lambda x: x["sharpe"])
print(f"\n最优权重: rule={best['rule']:.2f}, lgbm={best['lgbm']:.2f}")
