"""
数据初始化脚本

首次运行时，拉取全市场股票列表和基础数据。
后续每日更新由 main.py --update-data 完成。

用法:
    python init_data.py               # 抓取股票列表+基本面
    python init_data.py --codes top100  # 只下载成分股日线（快）
    python init_data.py --codes all     # 下载全市场日线（慢，约1小时）
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data.cache import CacheManager
from data.fetcher import DataFetcher
from data.universe import UniverseManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# 沪深300 + 中证500 成分股（用于快速初始化）
CSI300_SAMPLE = [
    "000001", "000002", "000858", "000651", "000333",
    "002415", "600036", "600519", "601318", "601166",
    "600900", "600276", "000568", "002304", "600309",
    "601888", "600887", "002594", "601012", "000725",
    # ... 添加更多
]


def main():
    parser = argparse.ArgumentParser(description="初始化市场数据")
    parser.add_argument(
        "--codes", default="top100",
        choices=["top100", "all"],
        help="下载日线范围：top100=成分股样本，all=全市场（慢）"
    )
    args = parser.parse_args()

    cache = CacheManager()
    fetcher = DataFetcher(cache)

    # 1. 股票列表
    logger.info("Step 1/3: Fetching stock list...")
    stock_df = fetcher.fetch_stock_list()
    logger.info(f"Stock list: {len(stock_df)} stocks")

    # 2. 基本面数据
    logger.info("Step 2/3: Fetching fundamental data...")
    try:
        fetcher.fetch_fundamental()
    except Exception as e:
        logger.warning(f"Fundamental fetch failed: {e}")

    # 3. 日线数据
    logger.info("Step 3/3: Fetching daily data...")
    if args.codes == "top100":
        # 用预设的成分股样本
        codes = CSI300_SAMPLE
        logger.info(f"Downloading daily data for {len(codes)} sample stocks...")
    else:
        # 全市场
        universe = UniverseManager(cache)
        universe_df = universe.get_universe()
        codes = universe_df["code"].tolist()
        logger.info(f"Downloading daily data for {len(codes)} stocks (this may take 1+ hour)...")

    fetcher.batch_fetch_daily(codes)

    logger.info("Initialization complete!")
    logger.info(f"Cached stocks: {len(cache.get_cached_codes())}")
    logger.info("Run 'python main.py' to generate today's report.")


if __name__ == "__main__":
    main()
