"""
技术指标特征计算

基于 pandas-ta 计算常用技术指标，输入为单只股票日线 DataFrame，
输出为截面特征（最新一行或指定日期行）。
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

try:
    import pandas_ta as ta
except ImportError:
    ta = None

from concurrent.futures import ThreadPoolExecutor, as_completed
from config import get_config
from features.defensive import compute_defensive_features

logger = logging.getLogger(__name__)


def _rolling_safe(series: pd.Series, window: int) -> pd.Series:
    """安全滚动均值，数据不足时返回 NaN"""
    return series.rolling(window=window, min_periods=max(1, window // 2)).mean()


class TechnicalFeatures:
    """技术指标计算器"""

    def __init__(self):
        cfg = get_config()["technical"]
        self.ma_short = cfg["ma_short"]
        self.ma_mid = cfg["ma_mid"]
        self.ma_long = cfg["ma_long"]
        self.ma_trend = cfg["ma_trend"]
        self.rsi_period = cfg["rsi_period"]
        self.rsi_oversold = cfg["rsi_oversold"]
        self.rsi_overbought = cfg["rsi_overbought"]
        self.macd_fast = cfg["macd_fast"]
        self.macd_slow = cfg["macd_slow"]
        self.macd_signal = cfg["macd_signal"]
        self.bb_period = cfg["bb_period"]
        self.bb_std = cfg["bb_std"]
        self.volume_ma = cfg["volume_ma"]

    def compute(
        self,
        daily_df: pd.DataFrame,
        as_of_date: Optional[str] = None,
    ) -> Optional[dict]:
        """
        计算单只股票的技术特征。

        参数:
            daily_df: 日线 DataFrame，含 trade_date/open/high/low/close/volume/amount/turnover
            as_of_date: 截止日期（回测用），None 则取最新

        返回:
            dict of features，或 None（数据不足）
        """
        df = daily_df

        if as_of_date:
            df = df[df["trade_date"] <= as_of_date]

        if len(df) < self.ma_mid:
            return None  # 数据不足

        close = df["close"]
        high = df["high"]
        low = df["low"]
        volume = df["volume"]
        amount = df.get("amount", pd.Series(dtype=float))
        turnover = df.get("turnover", pd.Series(dtype=float))

        features = {}

        # ------ 均线系统 ------
        ma5 = _rolling_safe(close, self.ma_short)
        ma20 = _rolling_safe(close, self.ma_mid)
        ma60 = _rolling_safe(close, self.ma_long)
        ma120 = _rolling_safe(close, self.ma_trend)

        latest_close = close.iloc[-1]
        features["close"] = latest_close
        features["ma5"] = ma5.iloc[-1]
        features["ma20"] = ma20.iloc[-1]
        features["ma60"] = ma60.iloc[-1]
        features["ma120"] = ma120.iloc[-1]

        # 价格相对各均线的偏离度（%）
        features["close_vs_ma5"] = (latest_close / ma5.iloc[-1] - 1) if ma5.iloc[-1] > 0 else np.nan
        features["close_vs_ma20"] = (latest_close / ma20.iloc[-1] - 1) if ma20.iloc[-1] > 0 else np.nan
        features["close_vs_ma60"] = (latest_close / ma60.iloc[-1] - 1) if ma60.iloc[-1] > 0 else np.nan
        features["close_vs_ma120"] = (latest_close / ma120.iloc[-1] - 1) if ma120.iloc[-1] > 0 else np.nan

        # 均线多头排列得分（MA5 > MA20 > MA60 > MA120）
        ma_values = [ma5.iloc[-1], ma20.iloc[-1], ma60.iloc[-1], ma120.iloc[-1]]
        ma_bull_count = sum(
            ma_values[i] > ma_values[i + 1]
            for i in range(len(ma_values) - 1)
            if not (np.isnan(ma_values[i]) or np.isnan(ma_values[i + 1]))
        )
        features["ma_bull_count"] = ma_bull_count  # 0~3，越大趋势越强

        # MA5 vs MA20 金叉/死叉（最近5日内）
        cross_window = min(5, len(df))
        ma5_recent = ma5.iloc[-cross_window:]
        ma20_recent = ma20.iloc[-cross_window:]
        golden_cross = (
            (ma5_recent.iloc[-1] > ma20_recent.iloc[-1]) and
            (ma5_recent.iloc[0] <= ma20_recent.iloc[0])
        ) if cross_window > 1 else False
        death_cross = (
            (ma5_recent.iloc[-1] < ma20_recent.iloc[-1]) and
            (ma5_recent.iloc[0] >= ma20_recent.iloc[0])
        ) if cross_window > 1 else False
        features["golden_cross"] = int(golden_cross)
        features["death_cross"] = int(death_cross)

        # ------ RSI ------
        if ta is not None:
            rsi = ta.rsi(close, length=self.rsi_period)
        else:
            delta = close.diff()
            gain = delta.clip(lower=0).rolling(self.rsi_period).mean()
            loss = (-delta.clip(upper=0)).rolling(self.rsi_period).mean()
            rs = gain / loss.replace(0, np.nan)
            rsi = 100 - (100 / (1 + rs))

        features["rsi"] = rsi.iloc[-1] if rsi is not None else np.nan
        features["rsi_oversold"] = int(features["rsi"] < self.rsi_oversold) if not np.isnan(features["rsi"]) else 0
        features["rsi_overbought"] = int(features["rsi"] > self.rsi_overbought) if not np.isnan(features["rsi"]) else 0

        # ------ MACD ------
        if ta is not None:
            macd_df = ta.macd(
                close,
                fast=self.macd_fast,
                slow=self.macd_slow,
                signal=self.macd_signal,
            )
            if macd_df is not None and len(macd_df.columns) >= 3:
                macd_col = [c for c in macd_df.columns if "MACD_" in c and "h" not in c.lower() and "s" not in c.lower()]
                hist_col = [c for c in macd_df.columns if "h" in c.lower() or "H" in c]
                sig_col = [c for c in macd_df.columns if "s" in c.lower() and "MACD" in c]
                features["macd"] = macd_df[macd_col[0]].iloc[-1] if macd_col else np.nan
                features["macd_signal"] = macd_df[sig_col[0]].iloc[-1] if sig_col else np.nan
                features["macd_hist"] = macd_df[hist_col[0]].iloc[-1] if hist_col else np.nan
            else:
                features["macd"] = features["macd_signal"] = features["macd_hist"] = np.nan
        else:
            ema_fast = close.ewm(span=self.macd_fast).mean()
            ema_slow = close.ewm(span=self.macd_slow).mean()
            macd_line = ema_fast - ema_slow
            signal_line = macd_line.ewm(span=self.macd_signal).mean()
            features["macd"] = macd_line.iloc[-1]
            features["macd_signal"] = signal_line.iloc[-1]
            features["macd_hist"] = (macd_line - signal_line).iloc[-1]

        # MACD 金叉/死叉（最近3日）
        if ta is not None and "macd_hist" in features:
            features["macd_golden"] = int(features["macd_hist"] > 0)
        else:
            features["macd_golden"] = 0

        # ------ 布林带 ------
        if ta is not None:
            bb = ta.bbands(close, length=self.bb_period, std=self.bb_std)
            if bb is not None and len(bb.columns) >= 3:
                upper_col = [c for c in bb.columns if "U" in c]
                lower_col = [c for c in bb.columns if "L" in c]
                mid_col = [c for c in bb.columns if "M" in c]
                upper = bb[upper_col[0]].iloc[-1] if upper_col else np.nan
                lower = bb[lower_col[0]].iloc[-1] if lower_col else np.nan
                mid = bb[mid_col[0]].iloc[-1] if mid_col else np.nan
            else:
                upper = lower = mid = np.nan
        else:
            mid = _rolling_safe(close, self.bb_period).iloc[-1]
            std = close.rolling(self.bb_period).std().iloc[-1]
            upper = mid + self.bb_std * std
            lower = mid - self.bb_std * std

        features["bb_upper"] = upper
        features["bb_lower"] = lower
        features["bb_mid"] = mid
        if not any(np.isnan(v) for v in [latest_close, upper, lower, mid]) and (upper - lower) > 0:
            features["bb_position"] = (latest_close - lower) / (upper - lower)  # 0=下轨, 1=上轨
        else:
            features["bb_position"] = np.nan

        # ------ 量价关系 ------
        vol_ma = _rolling_safe(volume, self.volume_ma)
        features["volume_ratio"] = (volume.iloc[-1] / vol_ma.iloc[-1]) if vol_ma.iloc[-1] > 0 else np.nan
        features["turnover"] = turnover.iloc[-1] if len(turnover) > 0 else np.nan

        # 近期放量（成交量比均量>150%）
        features["volume_surge"] = int(features.get("volume_ratio", 0) > 1.5)

        # 量价配合：放量上涨 or 缩量下跌（看涨），放量下跌 or 缩量上涨（看跌）
        pct_change = close.pct_change().iloc[-1]
        vol_ratio = features.get("volume_ratio", 1.0) or 1.0
        if pct_change > 0 and vol_ratio > 1.2:
            features["price_volume_signal"] = 1    # 放量上涨，看多
        elif pct_change < 0 and vol_ratio < 0.8:
            features["price_volume_signal"] = 1    # 缩量下跌，看多
        elif pct_change < 0 and vol_ratio > 1.2:
            features["price_volume_signal"] = -1   # 放量下跌，看空
        else:
            features["price_volume_signal"] = 0

        # ------ 动量 ------
        # N日涨跌幅
        for n in [5, 10, 20, 60]:
            if len(close) >= n:
                features[f"mom_{n}d"] = (close.iloc[-1] / close.iloc[-n] - 1)
            else:
                features[f"mom_{n}d"] = np.nan

        # ------ 波动率 ------
        features["volatility_20d"] = close.pct_change().rolling(20).std().iloc[-1]

        # ATR (14日真实波动幅度)
        tr = pd.DataFrame({
            'hl': high - low,
            'hc': (high - close.shift(1)).abs(),
            'lc': (low - close.shift(1)).abs()
        }).max(axis=1)
        atr = tr.rolling(14).mean()
        features["atr_14d"] = atr.iloc[-1]
        features["atr_pct"] = (atr.iloc[-1] / latest_close) if latest_close > 0 else np.nan

        # 相对强度（20日收益 vs 市场基准）
        features["relative_strength"] = features.get("mom_20d", 0)

        # 最新涨跌幅
        features["pct_change"] = pct_change

        # 防守型特征（避免重复加载数据）
        try:
            def_feat = compute_defensive_features(df)
            features.update(def_feat)
        except Exception:
            pass

        return features


def compute_technical_features(
    codes: list[str],
    cache,
    as_of_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    批量计算技术指标特征，返回 DataFrame（index=code）。
    使用多线程并行加速。
    """
    calculator = TechnicalFeatures()
    rows = {}

    def _process(code: str):
        daily = cache.load_daily(code, end_date=as_of_date)
        if daily is None or len(daily) < 5:
            return code, None  # 标记为数据不足
        feat = calculator.compute(daily, as_of_date=as_of_date)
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

    # 补充数据不足的代码（用 NaN 填充），确保返回所有请求的代码
    missing_codes = [c for c in codes if c not in df.index]
    if missing_codes:
        import numpy as np
        missing_df = pd.DataFrame(
            index=missing_codes, columns=df.columns, dtype=float
        )
        missing_df[:] = np.nan
        df = pd.concat([df, missing_df])

    return df
