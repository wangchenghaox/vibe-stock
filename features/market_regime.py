"""市场环境判断模块"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.cache import CacheManager

class MarketRegime:
    def __init__(self):
        self.cache = CacheManager()

    def detect(self, index_code="sh.000300"):
        """判断当前市场状态"""
        df = self.cache.load_daily(index_code)
        return self._detect_from_df(df)

    def detect_at_date(self, as_of_date: str, index_code="sh.000300"):
        """判断指定日期的市场状态（回测用）"""
        df = self.cache.load_daily(index_code)
        if df is None or len(df) < 60:
            return "unknown"
        df = df[df["trade_date"] <= as_of_date]
        return self._detect_from_df(df)

    def _detect_from_df(self, df):
        """从 DataFrame 判断市场状态"""
        if df is None or len(df) < 60:
            return "unknown"

        close = df['close']
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        ma120 = close.rolling(120).mean()

        latest = close.iloc[-1]
        ma20_val = ma20.iloc[-1]
        ma60_val = ma60.iloc[-1]
        ma120_val = ma120.iloc[-1]

        # 牛市: 价格 > MA20 > MA60 > MA120
        if latest > ma20_val > ma60_val > ma120_val:
            return "bull"

        # 熊市: 价格 < MA20 < MA60 < MA120
        if latest < ma20_val < ma60_val < ma120_val:
            return "bear"

        return "sideways"

if __name__ == "__main__":
    regime = MarketRegime().detect()
    print(f"当前市场状态: {regime}")
