"""
数据抓取层 — 基于 akshare

负责从 akshare 拉取所有原始数据并写入 CacheManager。
所有抓取操作均支持增量更新，避免重复拉取历史数据。
"""
import logging
import time
from datetime import date, timedelta
from typing import Optional
import os

import akshare as ak
import pandas as pd
from tqdm import tqdm

from data.cache import CacheManager

logger = logging.getLogger(__name__)

# 禁用系统代理（macOS networksetup 会强制使用代理）
os.environ['NO_PROXY'] = '*'
os.environ['no_proxy'] = '*'

# A股各市场股票代码前缀映射（用于区分沪/深）
_EXCHANGE_MAP = {
    "6": "SH",   # 上交所主板
    "0": "SZ",   # 深交所主板/中小板
    "3": "SZ",   # 创业板
    "4": "BJ",   # 北交所
    "8": "BJ",
}

# akshare 接口限速（避免被封）
_SLEEP_BETWEEN = 1.0   # 秒
_SLEEP_ON_ERROR = 5.0  # 秒
_MAX_RETRIES = 3       # 最大重试次数


class DataFetcher:
    """A股数据抓取器"""

    def __init__(self, cache: Optional[CacheManager] = None):
        self.cache = cache or CacheManager()

    # ------------------------------------------------------------------
    # 股票列表
    # ------------------------------------------------------------------

    def fetch_stock_list(self) -> pd.DataFrame:
        """
        抓取全A股股票列表。
        返回列: code, name, market, industry, list_date
        """
        logger.info("Fetching full A-share stock list...")
        dfs = []

        # 沪深A股
        for market in ("沪深A股",):
            try:
                df = ak.stock_info_a_code_name()
                df = df.rename(columns={"code": "code", "name": "name"})
                dfs.append(df)
            except Exception as e:
                logger.error(f"Failed to fetch stock list: {e}")

        if not dfs:
            raise RuntimeError("Failed to fetch stock list from akshare")

        stock_df = pd.concat(dfs).drop_duplicates("code").reset_index(drop=True)

        # 补充上市日期和行业（来自股票基本信息）
        try:
            info_df = ak.stock_individual_info_em(symbol="000001")  # 测试接口
        except Exception:
            pass

        # 推断市场
        stock_df["market"] = stock_df["code"].apply(
            lambda c: _EXCHANGE_MAP.get(c[0], "SZ")
        )
        stock_df["list_date"] = ""
        stock_df["industry"] = ""

        self.cache.save_stock_list(stock_df)
        logger.info(f"Stock list fetched: {len(stock_df)} stocks")
        return stock_df

    # ------------------------------------------------------------------
    # 日线行情（增量）
    # ------------------------------------------------------------------

    def fetch_daily(
        self,
        code: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        adjust: str = "qfq",   # 前复权
    ) -> Optional[pd.DataFrame]:
        """
        抓取单只股票日线数据（前复权）。
        自动从本地最新日期往后增量拉取。
        """
        if start_date is None:
            latest = self.cache.get_latest_trade_date(code)
            if latest:
                # 从最新日期的下一天开始
                start_dt = pd.to_datetime(latest) + timedelta(days=1)
                start_date = start_dt.strftime("%Y%m%d")
            else:
                # 默认拉3年历史
                start_date = (date.today() - timedelta(days=365 * 3)).strftime("%Y%m%d")

        if end_date is None:
            end_date = date.today().strftime("%Y%m%d")

        if start_date >= end_date:
            return None  # 已是最新，无需更新

        # 重试机制
        for attempt in range(_MAX_RETRIES):
            try:
                df = ak.stock_zh_a_hist(
                    symbol=code,
                    period="daily",
                    start_date=start_date,
                    end_date=end_date,
                    adjust=adjust,
                )
                break
            except Exception as e:
                if attempt < _MAX_RETRIES - 1:
                    time.sleep(_SLEEP_ON_ERROR)
                    continue
                logger.warning(f"Failed to fetch daily for {code}: {type(e).__name__}: {str(e)[:100]}")
                return None

        if df is None or len(df) == 0:
            return None

        # 标准化列名
        col_map = {
            "日期": "trade_date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "振幅": "amplitude",
            "涨跌幅": "pct_change",
            "涨跌额": "change",
            "换手率": "turnover",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df["trade_date"] = df["trade_date"].astype(str)
        df["code"] = code

        self.cache.save_daily(code, df)
        return df

    def batch_fetch_daily(
        self,
        codes: list[str],
        start_date: Optional[str] = None,
        show_progress: bool = True,
        batch_size: int = 100,
    ) -> dict[str, int]:
        """批量增量更新日线数据，返回 {code: 新增条数}"""
        results = {}
        total = len(codes)

        for i in range(0, total, batch_size):
            batch = codes[i:i+batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(total + batch_size - 1)//batch_size} ({len(batch)} stocks)")

            iterator = tqdm(batch, desc=f"Batch {i//batch_size + 1}") if show_progress else batch

            for code in iterator:
                df = self.fetch_daily(code, start_date=start_date)
                results[code] = len(df) if df is not None else 0
                time.sleep(_SLEEP_BETWEEN)

            # 每批次后休息更长时间
            if i + batch_size < total:
                logger.info(f"Batch complete, sleeping 10s before next batch...")
                time.sleep(10)

        total_new = sum(results.values())
        success = sum(1 for v in results.values() if v > 0)
        logger.info(f"Batch fetch complete: {success}/{len(codes)} stocks succeeded, {total_new} new records")
        return results

    # ------------------------------------------------------------------
    # 基本面数据
    # ------------------------------------------------------------------

    def fetch_fundamental(self, codes: Optional[list] = None) -> pd.DataFrame:
        """
        抓取基本面指标（ROE/净利润增速）。
        使用逐股 stock_financial_analysis_indicator 接口（可靠）。
        codes: 指定股票代码列表；None 则使用本地已缓存的股票
        """
        logger.info("Fetching fundamental indicators...")

        if codes is None:
            codes = self.cache.get_cached_codes()

        today = pd.Timestamp.today().strftime("%Y-%m-%d")
        rows = []

        for code in tqdm(codes, desc="Fetching fundamentals"):
            try:
                df = ak.stock_financial_analysis_indicator(
                    symbol=code, start_year=str(pd.Timestamp.today().year - 1)
                )
                if df is None or len(df) == 0:
                    continue
                latest = df.iloc[-1]

                def safe_float(val):
                    try:
                        return float(str(val).replace("%", "").strip() or 0)
                    except (ValueError, TypeError):
                        return float("nan")

                rows.append({
                    "code": code,
                    "report_date": str(latest.get("日期", today))[:10],
                    "roe": safe_float(latest.get("净资产收益率(%)")),
                    "net_profit_yoy": safe_float(latest.get("净利润增长率(%)")),
                    "pe_ttm": float("nan"),    # 暂无可靠来源
                    "pb": float("nan"),
                    "ps_ttm": float("nan"),
                    "market_cap": float("nan"),
                })
            except Exception as e:
                logger.debug(f"Fundamental fetch failed for {code}: {e}")
            time.sleep(_SLEEP_BETWEEN)

        if not rows:
            logger.warning("No fundamental data fetched")
            return pd.DataFrame()

        result = pd.DataFrame(rows)
        self.cache.save_fundamental(result)
        logger.info(f"Fundamental data saved: {len(result)} stocks")
        return result

    def _fetch_roe_batch(self) -> Optional[pd.DataFrame]:
        """抓取全市场ROE和净利润增速（财务摘要）"""
        try:
            df = ak.stock_financial_analysis_indicator(symbol="all")
            if df is None or len(df) == 0:
                return None
            # 取最新一期数据
            df = df.sort_values("报告期").groupby("股票代码").last().reset_index()
            result = pd.DataFrame({
                "code": df.get("股票代码", pd.Series()),
                "roe": pd.to_numeric(df.get("净资产收益率", pd.Series()), errors="coerce"),
                "net_profit_yoy": pd.to_numeric(df.get("净利润同比增长率", pd.Series()), errors="coerce"),
            })
            return result
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 市场情绪数据
    # ------------------------------------------------------------------

    def fetch_market_sentiment(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        抓取市场情绪数据：北向资金净流入、融资余额、涨跌比。
        """
        logger.info("Fetching market sentiment data...")
        results = {}

        # 1. 北向资金
        try:
            df_north = ak.stock_em_hsgt_north_acc_flow_in_hist(symbol="全部")
            df_north = df_north.rename(columns={
                "日期": "trade_date",
                "当日净买入": "northbound_net",
            })[["trade_date", "northbound_net"]]
            df_north["trade_date"] = df_north["trade_date"].astype(str)
            results["north"] = df_north
        except Exception as e:
            logger.warning(f"Northbound flow fetch failed: {e}")

        # 2. 融资余额（上交所+深交所合计，取东财接口）
        try:
            df_margin = ak.stock_margin_account_info(start_date=start_date or "20230101")
            df_margin = df_margin.rename(columns={
                "日期": "trade_date",
                "融资余额": "margin_balance",
            })[["trade_date", "margin_balance"]]
            results["margin"] = df_margin
        except Exception as e:
            logger.warning(f"Margin balance fetch failed: {e}")

        # 3. 涨跌比
        try:
            df_ad = ak.stock_market_activity_legu()
            df_ad = df_ad[["日期", "上涨", "下跌"]].rename(columns={
                "日期": "trade_date",
                "上涨": "advance",
                "下跌": "decline",
            })
            df_ad["advance_decline"] = (
                pd.to_numeric(df_ad["advance"], errors="coerce") /
                (pd.to_numeric(df_ad["advance"], errors="coerce") +
                 pd.to_numeric(df_ad["decline"], errors="coerce"))
            )
            results["ad"] = df_ad[["trade_date", "advance_decline"]]
        except Exception as e:
            logger.warning(f"Advance/Decline ratio fetch failed: {e}")

        # 合并
        if not results:
            return pd.DataFrame()

        merged = None
        for df in results.values():
            if merged is None:
                merged = df
            else:
                merged = merged.merge(df, on="trade_date", how="outer")

        if merged is not None and len(merged) > 0:
            if start_date:
                merged = merged[merged["trade_date"] >= start_date]
            if end_date:
                merged = merged[merged["trade_date"] <= end_date]
            self.cache.save_market_sentiment(merged)

        return merged if merged is not None else pd.DataFrame()
