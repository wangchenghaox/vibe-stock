"""宏观和市场数据特征"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from data.multi_source import MultiSourceFetcher

def compute_longhu_features(code, fetcher, days=30):
    """计算龙虎榜特征"""
    features = {}

    # 获取最近30天龙虎榜数据
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')

    longhu_df = fetcher.fetch_longhu(code, start_date, end_date)

    if longhu_df is not None and len(longhu_df) > 0:
        features['longhu_count_30d'] = len(longhu_df)  # 30天上榜次数
        features['longhu_recent'] = 1  # 最近有上榜
    else:
        features['longhu_count_30d'] = 0
        features['longhu_recent'] = 0

    return features

