"""
模型训练入口 — 支持超参数自动搜索

使用历史数据训练 LightGBM 评分模型。
标签：未来 N 日收益率是否超过基准（二分类）。

超参数从 config.yaml 的 training 配置读取，支持网格搜索和随机搜索，
自动选择验证集 AUC 最高的参数组合。

用法:
    python train.py                           # 用配置中的默认参数空间搜索
    python train.py --start 2023-01-01        # 指定训练起始日期
    python train.py --forward-days 10         # 预测未来10日收益（默认5日）
    python train.py --output scoring/models/lgbm_custom.txt
    python train.py --strategy random --trials 30  # 随机搜索30组
"""
import argparse
import itertools
import logging
import random
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from data.cache import CacheManager
from data.universe import UniverseManager
from features.pipeline import build_feature_matrix
from scoring.lgbm_scorer import _get_feature_columns

FEATURE_COLUMNS = _get_feature_columns()

cfg = get_config()
_training_cfg = cfg.get("training", {})

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def build_training_data(
    cache: CacheManager,
    universe: UniverseManager,
    start_date: str,
    end_date: str,
    forward_days: int = 5,
    sample_freq: int = 5,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    构建训练数据集。
    标签：未来 forward_days 日收益率 > 0（二分类）
    """
    all_dates = _get_trading_days(cache, start_date, end_date)
    sample_dates = all_dates[::sample_freq]
    logger.info(f"Training dates: {len(sample_dates)} (sampled from {len(all_dates)})")

    X_list, y_list = [], []

    for i, trade_date in enumerate(sample_dates[:-forward_days]):
        logger.debug(f"Processing {trade_date} ({i+1}/{len(sample_dates)-forward_days})")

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
        y_batch = _compute_forward_returns(codes, cache, trade_date, future_date)

        aligned = X_batch.join(y_batch.rename("label"), how="inner")
        aligned = aligned.dropna(subset=["label"])

        if len(aligned) > 0:
            X_list.append(aligned[FEATURE_COLUMNS])
            y_list.append((aligned["label"] > 0).astype(int))

    if not X_list:
        raise ValueError("No training data could be built. Check data cache.")

    X = pd.concat(X_list, ignore_index=True)
    y = pd.concat(y_list, ignore_index=True)
    logger.info(f"Training dataset: {len(X)} samples, positive rate: {y.mean():.2%}")
    return X, y


def _compute_forward_returns(
    codes: list[str],
    cache: CacheManager,
    current_date: str,
    future_date: str,
) -> pd.Series:
    """计算各股票从 current_date 到 future_date 的收益率"""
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
    return pd.Series(returns)


def _get_trading_days(cache: CacheManager, start: str, end: str) -> list[str]:
    for code in cache.get_cached_codes()[:5]:
        df = cache.load_daily(code, start_date=start, end_date=end)
        if df is not None and len(df) > 10:
            return sorted(df["trade_date"].unique().tolist())
    return []


def _generate_param_combinations(param_space: dict, strategy: str, max_trials: int = 20):
    """
    根据搜索策略生成参数组合。

    返回:
        list[dict] — 每个元素是一组完整的超参数字典
    """
    keys = list(param_space.keys())
    values = [param_space[k] for k in keys]

    if strategy == "grid":
        combos = list(itertools.product(*values))
        logger.info(f"Grid search: {len(combos)} combinations")
        return [dict(zip(keys, combo)) for combo in combos]

    elif strategy == "random":
        all_combos = list(itertools.product(*values))
        total = len(all_combos)
        if total <= max_trials:
            logger.info(f"Total combinations ({total}) <= max_trials ({max_trials}), using grid search")
            return [dict(zip(keys, combo)) for combo in all_combos]
        selected = random.sample(all_combos, max_trials)
        logger.info(f"Random search: {max_trials} / {total} combinations")
        return [dict(zip(keys, combo)) for combo in selected]

    else:
        raise ValueError(f"Unknown search_strategy: {strategy}, expected 'grid' or 'random'")


def _train_single(
    params: dict,
    train_data,
    val_data,
    num_boost_round: int,
    early_stopping_rounds: int,
    log_period: int,
):
    """
    用一组参数训练 LightGBM，返回 (model, best_auc, best_iteration)。
    """
    import lightgbm as lgb

    callbacks = [lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)]
    if log_period > 0:
        callbacks.append(lgb.log_evaluation(period=log_period))

    model = lgb.train(
        params,
        train_data,
        num_boost_round=num_boost_round,
        valid_sets=[val_data],
        callbacks=callbacks,
    )

    best_auc = model.best_score.get("valid_0", {}).get("auc", 0.0)
    return model, best_auc, model.best_iteration


def train(
    start_date: str,
    end_date: str,
    forward_days: int = 5,
    output_path: str = None,
    strategy: str = None,
    random_trials: int = None,
):
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split

    # 读取训练配置
    train_cfg = _training_cfg
    param_space = train_cfg.get("param_space", {})
    fixed_params = train_cfg.get("fixed_params", {
        "objective": "binary",
        "metric": "auc",
        "verbose": -1,
        "n_jobs": -1,
    })
    num_boost_round = train_cfg.get("num_boost_round", 500)
    early_stopping_rounds = train_cfg.get("early_stopping_rounds", 30)
    log_period = train_cfg.get("log_evaluation_period", 0)
    sample_freq = train_cfg.get("sample_freq", 5)

    # 搜索策略
    if strategy is None:
        strategy = train_cfg.get("search_strategy", "grid")
    if random_trials is None:
        random_trials = train_cfg.get("random_search_trials", 20)

    cache = CacheManager()
    universe = UniverseManager(cache)

    logger.info("Building training dataset...")
    X, y = build_training_data(
        cache, universe, start_date, end_date,
        forward_days=forward_days, sample_freq=sample_freq,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}")

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    # 生成参数组合
    param_combos = _generate_param_combinations(param_space, strategy, random_trials)

    # 遍历搜索
    results = []
    best_auc = -1.0
    best_model = None
    best_params = None
    best_iteration = 0

    logger.info("=" * 50)
    logger.info(f"Starting hyperparameter search ({strategy})...")
    logger.info("=" * 50)

    for idx, combo in enumerate(param_combos, 1):
        # 合并固定参数与搜索参数
        trial_params = {**fixed_params, **combo}

        logger.info(f"[{idx}/{len(param_combos)}] Params: {combo}")

        model, auc, iteration = _train_single(
            trial_params,
            train_data,
            val_data,
            num_boost_round,
            early_stopping_rounds,
            log_period,
        )

        logger.info(f"[{idx}/{len(param_combos)}] Best AUC: {auc:.6f} (iteration: {iteration})")

        results.append({
            "rank": idx,
            "auc": auc,
            "iteration": iteration,
            **combo,
        })

        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_params = combo
            best_iteration = iteration
            logger.info(f"*** New best AUC: {auc:.6f} ***")

    # 输出搜索汇总
    results_df = pd.DataFrame(results).sort_values("auc", ascending=False)
    logger.info("=" * 50)
    logger.info("Hyperparameter search completed")
    logger.info(f"Best AUC: {best_auc:.6f}")
    logger.info(f"Best params: {best_params}")
    logger.info(f"Best iteration: {best_iteration}")
    logger.info("-" * 50)
    logger.info("Top 5 results:")
    for _, row in results_df.head(5).iterrows():
        param_str = ", ".join(f"{k}={row[k]}" for k in param_space.keys())
        logger.info(f"  AUC={row['auc']:.6f} | {param_str}")
    logger.info("=" * 50)

    # 用最优参数重新训练（使用全部数据 + 最佳迭代次数）
    if best_model is not None:
        logger.info(f"Retraining best model with full data (best_iteration={best_iteration})...")
        final_params = {**fixed_params, **best_params}
        full_data = lgb.Dataset(X, label=y)
        best_model = lgb.train(
            final_params,
            full_data,
            num_boost_round=best_iteration,
        )

        # 特征重要性
        importance = pd.Series(
            best_model.feature_importance(importance_type="gain"),
            index=FEATURE_COLUMNS,
        ).sort_values(ascending=False)
        logger.info("Top feature importances:")
        for feat, imp in importance.head(10).items():
            logger.info(f"  {feat}: {imp:.1f}")

    # 保存模型
    if output_path is None:
        today = date.today().strftime("%Y%m%d")
        output_path = f"scoring/models/lgbm_{today}.txt"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    if best_model is not None:
        best_model.save_model(output_path)
        logger.info(f"Model saved: {output_path}")

    # 保存搜索报告
    report_path = Path(output_path).with_suffix(".search_report.csv")
    results_df.to_csv(report_path, index=False)
    logger.info(f"Search report saved: {report_path}")

    return output_path, best_auc, best_params


def main():
    parser = argparse.ArgumentParser(description="LightGBM 模型训练（支持超参数搜索）")
    parser.add_argument("--start", default="2023-01-01", help="训练数据起始日期")
    parser.add_argument("--end", default=date.today().strftime("%Y-%m-%d"),
                        help="训练数据结束日期")
    parser.add_argument("--forward-days", type=int, default=5,
                        help="预测未来 N 日收益（默认5日）")
    parser.add_argument("--output", default=None, help="模型保存路径")
    parser.add_argument("--strategy", default=None, choices=["grid", "random"],
                        help="搜索策略（覆盖配置）")
    parser.add_argument("--trials", type=int, default=None,
                        help="随机搜索采样次数（覆盖配置）")
    args = parser.parse_args()

    output, best_auc, best_params = train(
        start_date=args.start,
        end_date=args.end,
        forward_days=args.forward_days,
        output_path=args.output,
        strategy=args.strategy,
        random_trials=args.trials,
    )
    print(f"\n模型已保存: {output}")
    print(f"最佳验证 AUC: {best_auc:.6f}")
    print(f"最佳参数: {best_params}")
    print("\n使用此模型请将 scoring/models/lgbm_*.txt 设为最新，")
    print("或在 config.yaml 中指定模型路径。")


if __name__ == "__main__":
    main()
