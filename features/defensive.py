"""防守型特征"""
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional


def _compute_single(df):
    """计算单只股票的防守型特征"""
    if df is None or len(df) < 20:
        return None
    close = df['close']
    high = df['high']
    low = df['low']

    features = {}

    # 下跌加速度（最近5日负收益比例）
    returns = close.pct_change()
    features['downside_acceleration'] = (returns < 0).rolling(5).mean().iloc[-1]

    # 支撑位距离（当前价距20日最低点的距离）
    support_20d = low.rolling(20).min()
    latest_close = close.iloc[-1]
    features['support_distance'] = (latest_close - support_20d.iloc[-1]) / latest_close if latest_close > 0 else np.nan

    # 波动率突增（5日波动率 / 20日波动率）
    vol_20d = returns.rolling(20).std()
    vol_5d = returns.rolling(5).std()
    features['volatility_spike'] = vol_5d.iloc[-1] / vol_20d.iloc[-1] if vol_20d.iloc[-1] > 0 else 1.0

    return features


def compute_defensive_features(
    codes: list[str],
    cache,
    as_of_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    批量计算防守型特征，返回 DataFrame（index=code）。
    接口与 technical/fundamental 保持一致，供 registry 调用。
    """
    rows = {}

    def _process(code: str):
        daily = cache.load_daily(code, end_date=as_of_date)
        if daily is None or len(daily) < 20:
            return code, None
        feat = _compute_single(daily)
        return code, feat if feat is not None else None

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(_process, code): code for code in codes}
        for future in as_completed(futures):
            code, feat = future.result()
            if feat is not None:
                rows[code] = feat

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "code"

    # 补充缺失代码
    missing_codes = [c for c in codes if c not in df.index]
    if missing_codes:
        missing_df = pd.DataFrame(index=missing_codes, columns=df.columns, dtype=float)
        missing_df[:] = np.nan
        df = pd.concat([df, missing_df])

    return df
