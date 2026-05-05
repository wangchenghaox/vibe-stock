"""
回测入口

用法:
    python backtest.py --start 2025-01-01 --end 2025-12-31
    python backtest.py --start 2025-01-01 --end 2025-12-31 --capital 300000
    python backtest.py --start 2025-01-01 --end 2025-12-31 --mode ensemble
"""
import argparse
import logging
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).parent))

from backtest.engine import BacktestEngine
from features.feature_cache import FeatureCache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="A股策略回测")
    parser.add_argument("--start", required=True, help="回测开始日期，格式 YYYY-MM-DD")
    parser.add_argument("--end", default=date.today().strftime("%Y-%m-%d"),
                        help="回测结束日期，格式 YYYY-MM-DD（默认今天）")
    parser.add_argument("--capital", type=float, default=None,
                        help="回测初始资金（元），None 则用配置文件")
    parser.add_argument("--output", default=None,
                        help="报告输出路径，默认 reports/backtest/bt_{start}_{end}.md")
    parser.add_argument("--clear-cache", action="store_true",
                        help="回测前清空特征缓存")
    args = parser.parse_args()

    if args.clear_cache:
        logger.info("Clearing feature cache...")
        FeatureCache().clear_all()
        logger.info("Feature cache cleared. Exiting.")
        return

    if args.output is None:
        start_s = args.start.replace("-", "")
        end_s = args.end.replace("-", "")
        args.output = f"reports/backtest/bt_{start_s}_{end_s}.md"

    logger.info(f"Backtest: {args.start} → {args.end}, capital={args.capital}")

    engine = BacktestEngine(capital=args.capital)
    result = engine.run(start_date=args.start, end_date=args.end)
    engine.save_report(result, args.output)

    # 打印摘要
    metrics = result["metrics"]
    print(f"\n{'='*50}")
    print(f"回测完成: {args.start} → {args.end}")
    print(f"初始资金: ¥{result['initial_capital']:,.0f}")
    print(f"最终价值: ¥{result['final_value']:,.0f}")
    print(f"总收益率: {metrics.get('total_return', 0):.2%}")
    print(f"年化收益: {metrics.get('annual_return', 0):.2%}")
    print(f"最大回撤: {metrics.get('max_drawdown', 0):.2%}")
    print(f"Sharpe:   {metrics.get('sharpe_ratio', 0):.3f}")
    if "benchmark_return" in metrics:
        print(f"基准收益: {metrics.get('benchmark_return', 0):.2%}")
        print(f"超额Alpha: {metrics.get('alpha', 0):.2%}")
    print(f"报告保存: {args.output}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
