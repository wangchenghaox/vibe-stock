"""特征缓存"""
import pandas as pd
from pathlib import Path

CACHE_DIR = Path(__file__).parent.parent / "data" / "features"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def save_features(X, y, name="training"):
    """保存特征和标签"""
    path = CACHE_DIR / f"{name}.parquet"
    df = X.copy()
    df['label'] = y
    df.to_parquet(path, compression='snappy')
    print(f"Features saved: {path} ({len(df)} samples)")

def load_features(name="training"):
    """加载特征和标签"""
    path = CACHE_DIR / f"{name}.parquet"
    if not path.exists():
        return None, None
    df = pd.read_parquet(path)
    y = df['label']
    X = df.drop('label', axis=1)
    print(f"Features loaded: {path} ({len(df)} samples)")
    return X, y
