"""
快速训练脚本 — 跳过超参数搜索，使用固定参数。
用于验证 disclosure_date 修复后的数据效果。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import logging
import lightgbm as lgb
from sklearn.model_selection import train_test_split

from config import get_config
from data.cache import CacheManager
from data.universe import UniverseManager
from features.pipeline import build_feature_matrix
from scoring.lgbm_scorer import _get_feature_columns

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

FEATURE_COLUMNS = _get_feature_columns()


def _get_trading_days(cache, start, end):
    for code in cache.get_cached_codes()[:5]:
        df = cache.load_daily(code, start_date=start, end_date=end)
        if df is not None and len(df) > 10:
            return sorted(df["trade_date"].unique().tolist())
    return []


def _compute_forward_returns(codes, cache, current_date, future_date):
    returns = {}
    for code in codes:
        cur = cache.load_daily(code, start_date=current_date, end_date=current_date)
        fut = cache.load_daily(code, start_date=future_date, end_date=future_date)
        if cur is None or fut is None or len(cur) == 0 or len(fut) == 0:
            continue
        cur_price = float(cur["close"].iloc[-1])
        fut_price = float(fut["close"].iloc[-1])
        if cur_price > 0:
            returns[code] = (fut_price / cur_price) - 1
    return returns


def build_training_data(
    cache, universe, start_date, end_date, forward_days=5, sample_freq=5
):
    all_dates = _get_trading_days(cache, start_date, end_date)
    sample_dates = all_dates[::sample_freq]
    logger.info(f"Training dates: {len(sample_dates)} (sampled from {len(all_dates)})")

    X_list, y_list = [], []
    for i, trade_date in enumerate(sample_dates[:-forward_days]):
        universe_df = universe.get_universe(as_of_date=trade_date)
        codes = universe_df["code"].tolist()

        stock_features, _ = build_feature_matrix(codes, cache, as_of_date=trade_date)
        if stock_features.empty:
            continue

        available = [c for c in FEATURE_COLUMNS if c in stock_features.columns]
        X_batch = stock_features[available].copy()
        for col in FEATURE_COLUMNS:
            if col not in X_batch.columns:
                X_batch[col] = 0.0
        X_batch = X_batch[FEATURE_COLUMNS].fillna(0)

        future_date_idx = min(i + forward_days, len(all_dates) - 1)
        future_date = all_dates[future_date_idx]
        y_dict = _compute_forward_returns(codes, cache, trade_date, future_date)
        y_batch = pd.Series(y_dict, name="label")

        aligned = X_batch.join(y_batch, how="inner")
        aligned = aligned.dropna(subset=["label"])

        if len(aligned) > 0:
            X_list.append(aligned[FEATURE_COLUMNS])
            y_list.append((aligned["label"] > 0).astype(int))

    X = pd.concat(X_list, ignore_index=True)
    y = pd.concat(y_list, ignore_index=True)
    logger.info(f"Training dataset: {len(X)} samples, positive rate: {y.mean():.2%}")
    return X, y


def main():
    cache = CacheManager()
    universe = UniverseManager(cache)

    logger.info("Building training dataset with fixed disclosure_date...")
    X, y = build_training_data(
        cache, universe,
        start_date="2023-01-01",
        end_date="2025-12-31",
        forward_days=5,
        sample_freq=5,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}")

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "n_jobs": -1,
    }

    logger.info(f"Training with fixed params: {params}")
    model = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    best_auc = model.best_score["valid_0"]["auc"]
    best_iteration = model.best_iteration
    logger.info(f"Best AUC: {best_auc:.6f} (iteration: {best_iteration})")

    # 用全部数据重新训练
    logger.info(f"Retraining with full data (best_iteration={best_iteration})...")
    full_data = lgb.Dataset(X, label=y)
    final_model = lgb.train(params, full_data, num_boost_round=best_iteration)

    # 特征重要性
    importance = pd.Series(
        final_model.feature_importance(importance_type="gain"),
        index=FEATURE_COLUMNS,
    ).sort_values(ascending=False)
    logger.info("Feature importances:")
    for feat, imp in importance.items():
        logger.info(f"  {feat}: {imp:.1f}")

    # 保存
    output_path = "scoring/models/lgbm_disclosure_fixed.txt"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    final_model.save_model(output_path)
    logger.info(f"Model saved: {output_path}")

    # 统计基本面特征在训练数据中的非零比例
    fund_cols = ["pe_score", "pb_score", "roe_score", "growth_score"]
    logger.info("Fundamental feature non-zero ratios in training data:")
    for col in fund_cols:
        if col in X.columns:
            ratio = (X[col] != 0).mean()
            logger.info(f"  {col}: {ratio:.2%}")


if __name__ == "__main__":
    import pandas as pd
    main()
