"""训练XGBoost模型"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
from data.cache import CacheManager
from data.universe import UniverseManager
from features.pipeline import build_feature_matrix
from features.enhanced import compute_enhanced_features
from features.cache import save_features, load_features

def prepare_training_data(start_date, end_date, forward_days=10):
    cache = CacheManager()
    universe_mgr = UniverseManager(cache)

    dates = pd.date_range(start_date, end_date, freq='B')
    X_list, y_list = [], []

    for date in tqdm(dates, desc="Preparing data"):
        date_str = date.strftime('%Y-%m-%d')
        universe = universe_mgr.get_universe(as_of_date=date_str)
        if len(universe) == 0:
            continue

        codes = universe['code'].tolist()
        features, _ = build_feature_matrix(codes, cache, as_of_date=date_str)

        # 添加增强特征
        for code in features.index:
            df = cache.load_daily(code)
            if df is not None and len(df) > 60:
                enhanced = compute_enhanced_features(df)
                for k, v in enhanced.items():
                    features.loc[code, k] = v

        # 计算标签
        labels = []
        for code in features.index:
            df = cache.load_daily(code)
            if df is None:
                labels.append(np.nan)
                continue

            idx = df[df['trade_date'] == date_str].index
            if len(idx) == 0 or idx[0] + forward_days >= len(df):
                labels.append(np.nan)
                continue

            future_return = (df.iloc[idx[0] + forward_days]['close'] / df.iloc[idx[0]]['close']) - 1
            labels.append(1 if future_return > 0.05 else 0)

        features['label'] = labels
        features = features.dropna(subset=['label'])

        if len(features) > 0:
            X_list.append(features.drop('label', axis=1))
            y_list.append(features['label'])

    X = pd.concat(X_list)
    y = pd.concat(y_list)
    return X, y

def train_xgboost(X, y, output_path):
    import xgboost as xgb
    from sklearn.model_selection import train_test_split

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    params = {
        'objective': 'binary:logistic',
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'eval_metric': 'auc',
    }

    model = xgb.train(
        params, dtrain,
        num_boost_round=500,
        evals=[(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds=50,
        verbose_eval=50
    )

    model.save_model(output_path)
    print(f"Model saved: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--forward-days", type=int, default=10)
    parser.add_argument("--output", default="scoring/models/xgb_enhanced.json")
    parser.add_argument("--use-cache", action="store_true", help="Use cached features")
    args = parser.parse_args()

    cache_name = f"xgb_{args.start}_{args.end}_fwd{args.forward_days}"

    if args.use_cache:
        X, y = load_features(cache_name)
        if X is not None:
            print(f"Training samples: {len(X)}, Positive rate: {y.mean():.2%}")
            print("Training XGBoost...")
            train_xgboost(X, y, args.output)
            sys.exit(0)
        print("Cache not found, preparing data...")

    print("Preparing training data...")
    X, y = prepare_training_data(args.start, args.end, args.forward_days)
    print(f"Training samples: {len(X)}, Positive rate: {y.mean():.2%}")

    save_features(X, y, cache_name)

    print("Training XGBoost...")
    train_xgboost(X, y, args.output)
