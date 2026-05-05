"""多数据源管理器"""
import pandas as pd
import logging

logger = logging.getLogger(__name__)

class MultiSourceFetcher:
    """整合多个数据源"""

    def __init__(self):
        self.sources = {}
        self._init_sources()

    def _init_sources(self):
        """初始化数据源"""
        # efinance
        try:
            import efinance as ef
            self.sources['efinance'] = ef
            logger.info("efinance initialized")
        except ImportError:
            logger.warning("efinance not installed: pip install efinance")

        # Tushare Pro
        try:
            import tushare as ts
            token = self._get_tushare_token()
            if token:
                ts.set_token(token)
                self.sources['tushare'] = ts.pro_api()
                logger.info("Tushare Pro initialized")
        except ImportError:
            logger.warning("tushare not installed: pip install tushare")

    def _get_tushare_token(self):
        """从环境变量获取Tushare token"""
        import os
        return os.getenv('TUSHARE_TOKEN')

    def fetch_north_flow(self, date=None):
        """获取北向资金流向"""
        if 'efinance' not in self.sources:
            return None

        try:
            ef = self.sources['efinance']
            df = ef.stock.get_north_money_flow()
            if date:
                df = df[df['日期'] == date]
            return df
        except Exception as e:
            logger.error(f"Failed to fetch north flow: {e}")
            return None

    def fetch_longhu(self, code, start_date=None, end_date=None):
        """获取龙虎榜数据"""
        if 'efinance' not in self.sources:
            return None

        try:
            ef = self.sources['efinance']
            # efinance使用股票代码（不带前缀）
            stock_code = code.split('.')[-1]
            df = ef.stock.get_daily_billboard(stock_code)
            if df is not None and len(df) > 0:
                if start_date:
                    df = df[df['上榜日'] >= start_date]
                if end_date:
                    df = df[df['上榜日'] <= end_date]
            return df
        except Exception as e:
            logger.debug(f"No longhu data for {code}: {e}")
            return None

    def fetch_industry_index(self, industry_code):
        """获取行业指数数据"""
        if 'efinance' not in self.sources:
            return None

        try:
            ef = self.sources['efinance']
            df = ef.stock.get_quote_history(industry_code)
            return df
        except Exception as e:
            logger.error(f"Failed to fetch industry {industry_code}: {e}")
            return None

    def fetch_financial_tushare(self, code, fields=None):
        """从Tushare获取财务数据"""
        if 'tushare' not in self.sources:
            return None

        try:
            ts_code = code.replace('.', '')
            if code.startswith('6'):
                ts_code += '.SH'
            else:
                ts_code += '.SZ'

            pro = self.sources['tushare']
            df = pro.income(ts_code=ts_code, fields=fields)
            return df
        except Exception as e:
            logger.error(f"Failed to fetch financial for {code}: {e}")
            return None
