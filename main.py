"""
实盘日报主入口

每日收盘后执行，生成当日投资建议报告。

用法:
    python main.py                    # 生成今日报告
    python main.py --date 2026-02-28  # 指定日期
    python main.py --no-llm           # 不调用 LLM（纯规则）
    python main.py --provider kimi    # 指定 LLM provider
    python main.py --update-data      # 先更新数据再生成报告
"""
import argparse
import logging
import sys
from datetime import date
from pathlib import Path

# 确保项目根目录在 Python 路径中
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from data.cache import CacheManager
from data.fetcher import DataFetcher
from data.universe import UniverseManager
from features.pipeline import build_feature_matrix
from features.market_regime import MarketRegime
from features.dynamic_weights import get_dynamic_weights
from scoring import create_scorer
from portfolio.capital import CapitalManager
from report.daily import generate_daily_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def run(
    trade_date: str,
    update_data: bool = False,
    use_llm: bool = True,
    llm_provider: str = None,
):
    cfg = get_config()
    cache = CacheManager()

    # 0. 市场环境判断
    logger.info("Detecting market regime...")
    regime = MarketRegime().detect()
    logger.info(f"Market regime: {regime}")

    if regime == "bear":
        logger.warning("⚠️ 熊市环境，建议空仓观望")
        print("\n⚠️ 当前为熊市环境，建议空仓观望，不生成交易信号")
        return

    # 动态调整权重
    weights = get_dynamic_weights(regime)
    cfg["scoring"]["ensemble_weights"] = weights
    logger.info(f"Dynamic weights: rule={weights['rule']:.2f}, lgbm={weights['lgbm']:.2f}")

    # 震荡市降低仓位
    if regime == "sideways":
        cfg["capital"]["max_utilization"] = 0.50
        logger.info("Sideways market: reducing max utilization to 50%")

    # 1. 更新数据（可选）
    if update_data:
        logger.info("Updating market data...")
        fetcher = DataFetcher(cache)
        fetcher.fetch_stock_list()
        fetcher.fetch_fundamental()
        fetcher.fetch_market_sentiment()
        # 增量更新日线（只更新已缓存的股票）
        cached_codes = cache.get_cached_codes()
        if cached_codes:
            fetcher.batch_fetch_daily(cached_codes[:200])  # 限速，每次更新200支
        logger.info("Data update complete")

    # 2. 获取股票池
    logger.info("Loading universe...")
    universe_mgr = UniverseManager(cache)
    universe_df = universe_mgr.get_universe(as_of_date=trade_date)
    codes = universe_df["code"].tolist()
    name_map = dict(zip(universe_df["code"], universe_df["name"]))

    if not codes:
        logger.error("No stocks in universe after filtering")
        return

    logger.info(f"Universe size: {len(codes)} stocks")

    # 3. 计算特征
    logger.info("Computing features...")
    stock_features, market_features = build_feature_matrix(
        codes, cache, as_of_date=trade_date
    )

    if stock_features.empty:
        logger.error("No features computed, check data cache")
        return

    # 4. 评分
    logger.info("Scoring stocks...")
    scorer = create_scorer()
    scores = scorer.score(stock_features)

    # 加入市场情绪调整
    sentiment_adj = market_features.get("market_sentiment_score", 0)
    scores = (scores + sentiment_adj * 0.3).clip(-10, 10)

    logger.info(f"Scored {len(scores)} stocks, top score: {scores.max():.2f}")

    # 5. 获取现价
    price_map = {}
    for code in scores.index:
        daily = cache.load_daily(code, start_date=trade_date, end_date=trade_date)
        if daily is not None and len(daily) > 0:
            price_map[code] = float(daily["close"].iloc[-1])

    # 6. 资金评估
    logger.info("Evaluating capital constraints...")
    capital_mgr = CapitalManager()
    features_map = {
        code: stock_features.loc[code].to_dict()
        for code in stock_features.index
        if code in price_map
    }
    recommendations = capital_mgr.batch_evaluate(
        scores[list(price_map.keys())],
        price_map,
        name_map,
        features_map,
    )

    # 7. 生成报告
    logger.info("Generating report...")
    report_path = generate_daily_report(
        trade_date=trade_date,
        recommendations=recommendations,
        market_features=market_features,
        use_llm=use_llm,
        llm_provider=llm_provider,
    )

    logger.info(f"Report generated: {report_path}")
    print(f"\nReport saved to: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="A股每日投资报告生成器")
    parser.add_argument(
        "--date", default=date.today().strftime("%Y-%m-%d"),
        help="分析日期，格式 YYYY-MM-DD（默认今天）"
    )
    parser.add_argument(
        "--update-data", action="store_true",
        help="生成报告前先更新市场数据"
    )
    parser.add_argument(
        "--no-llm", action="store_true",
        help="不调用 LLM，使用纯规则生成报告"
    )
    parser.add_argument(
        "--provider", default=None,
        choices=["claude", "kimi", "glm", "deepseek"],
        help="指定 LLM provider（覆盖配置文件）"
    )
    args = parser.parse_args()

    run(
        trade_date=args.date,
        update_data=args.update_data,
        use_llm=not args.no_llm,
        llm_provider=args.provider,
    )


if __name__ == "__main__":
    main()
