"""增量特征存储 - 列式存储，支持增量添加特征"""
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class FeatureStore:
    """特征仓库 - 每个特征单独存储"""

    def __init__(self, base_dir="data/feature_store"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save_feature(self, feature_name, data, date_range):
        """保存单个特征

        Args:
            feature_name: 特征名
            data: DataFrame, index=(date, code), columns=[feature_name]
            date_range: (start_date, end_date)
        """
        feature_dir = self.base_dir / feature_name
        feature_dir.mkdir(exist_ok=True)

        filename = f"{date_range[0]}_{date_range[1]}.parquet"
        path = feature_dir / filename
        data.to_parquet(path, compression='snappy')
        logger.info(f"Saved feature {feature_name}: {len(data)} rows")

    def load_feature(self, feature_name, date_range):
        """加载单个特征"""
        feature_dir = self.base_dir / feature_name
        filename = f"{date_range[0]}_{date_range[1]}.parquet"
        path = feature_dir / filename

        if not path.exists():
            return None

        return pd.read_parquet(path)

    def feature_exists(self, feature_name, date_range):
        """检查特征是否已存在"""
        feature_dir = self.base_dir / feature_name
        filename = f"{date_range[0]}_{date_range[1]}.parquet"
        return (feature_dir / filename).exists()

    def load_features(self, feature_names, date_range):
        """批量加载特征并合并"""
        dfs = []
        missing = []

        for name in feature_names:
            df = self.load_feature(name, date_range)
            if df is not None:
                dfs.append(df)
            else:
                missing.append(name)

        if missing:
            logger.warning(f"Missing features: {missing}")

        if not dfs:
            return None, missing

        # 合并所有特征
        result = pd.concat(dfs, axis=1)
        return result, missing
