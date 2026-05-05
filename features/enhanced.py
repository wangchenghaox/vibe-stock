"""增强技术特征"""
import pandas as pd
import numpy as np

def compute_enhanced_features(df):
    """计算增强技术特征"""
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    features = {}

    # 1. 多周期动量
    for period in [3, 7, 14, 30]:
        features[f'mom_{period}d'] = close.pct_change(period).iloc[-1]

    # 2. 加速度
    returns = close.pct_change()
    features['acceleration_5d'] = returns.rolling(5).mean().diff().iloc[-1]

    # 3. 波动率比率
    vol_5 = returns.rolling(5).std()
    vol_20 = returns.rolling(20).std()
    features['vol_ratio'] = vol_5.iloc[-1] / vol_20.iloc[-1] if vol_20.iloc[-1] > 0 else 1

    # 4. 价格位置
    high_60 = high.rolling(60).max()
    low_60 = low.rolling(60).min()
    features['price_position_60d'] = (close.iloc[-1] - low_60.iloc[-1]) / (high_60.iloc[-1] - low_60.iloc[-1]) if high_60.iloc[-1] > low_60.iloc[-1] else 0.5

    # 5. 成交量趋势
    vol_ma5 = volume.rolling(5).mean()
    vol_ma20 = volume.rolling(20).mean()
    features['volume_trend'] = vol_ma5.iloc[-1] / vol_ma20.iloc[-1] if vol_ma20.iloc[-1] > 0 else 1

    # 6. 振幅
    features['amplitude_20d'] = ((high - low) / close).rolling(20).mean().iloc[-1]

    # 7. 趋势强度
    ma10 = close.rolling(10).mean()
    ma30 = close.rolling(30).mean()
    features['trend_strength'] = (ma10.iloc[-1] - ma30.iloc[-1]) / ma30.iloc[-1] if ma30.iloc[-1] > 0 else 0

    return features
