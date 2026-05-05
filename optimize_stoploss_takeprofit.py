"""
止盈止损参数网格搜索

遍历 stop_loss / take_profit / trailing_stop 的不同组合，
直接调用 BacktestEngine API，复用特征缓存以提高效率。
"""
import sys
import io
import logging
from contextlib import redirect_stdout, redirect_stderr

# 关闭大量日志以减少噪音
logging.basicConfig(level=logging.ERROR)
for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.ERROR)

from config import get_config
from backtest.engine import BacktestEngine

START_DATE = "2023-01-01"
END_DATE = "2025-12-31"

# 参数网格
stop_loss_vals = [-0.10, -0.08, -0.06]
take_profit_vals = [0.12, 0.15, 0.20, 0.25]
trailing_stop_vals = [0.10, 0.12, 0.15]

results = []

total = len(stop_loss_vals) * len(take_profit_vals) * len(trailing_stop_vals)
count = 0

for sl in stop_loss_vals:
    for tp in take_profit_vals:
        for ts in trailing_stop_vals:
            count += 1
            print(f"\n[{count}/{total}] Testing: stop_loss={sl:.0%}, take_profit={tp:.0%}, trailing_stop={ts:.0%}")

            # 动态修改配置
            cfg = get_config()
            cfg["capital"]["stop_loss_pct"] = sl
            cfg["capital"]["take_profit_pct"] = tp
            cfg["capital"]["trailing_stop_pct"] = ts

            # 每次创建新的 engine（因为 risk_mgr 在 __init__ 中读取配置）
            engine = BacktestEngine()
            # 抑制回测输出
            f = io.StringIO()
            with redirect_stdout(f), redirect_stderr(f):
                result = engine.run(START_DATE, END_DATE)

            final_value = result["final_value"]
            total_return = (final_value / result["initial_capital"] - 1) * 100
            metrics = result["metrics"]
            sharpe = metrics.get("sharpe", 0)
            max_dd = metrics.get("max_drawdown", 0) * 100
            calmar = metrics.get("calmar", 0)
            trades = len(result["trades"])

            row = {
                "stop_loss": sl,
                "take_profit": tp,
                "trailing_stop": ts,
                "total_return": round(total_return, 2),
                "sharpe": round(sharpe, 3),
                "max_drawdown": round(max_dd, 2),
                "calmar": round(calmar, 3),
                "trades": trades,
                "final_value": round(final_value, 0),
            }
            results.append(row)
            print(f"  → 收益 {total_return:.2f}%, Sharpe {sharpe:.3f}, 回撤 {max_dd:.2f}%, 交易 {trades}笔")

# 输出汇总
print("\n" + "=" * 80)
print("网格搜索完成！")
print("=" * 80)

# 按收益排序
results_sorted = sorted(results, key=lambda r: r["total_return"], reverse=True)

print("\n按总收益排序 Top 10:")
print(f"{'stop_loss':>10} {'take_profit':>12} {'trail_stop':>11} {'收益':>8} {'Sharpe':>8} {'回撤':>8} {'交易':>6}")
print("-" * 80)
for r in results_sorted[:10]:
    print(f"{r['stop_loss']:>10.0%} {r['take_profit']:>12.0%} {r['trailing_stop']:>11.0%} {r['total_return']:>7.2f}% {r['sharpe']:>8.3f} {r['max_drawdown']:>7.2f}% {r['trades']:>6}")

# 按 Sharpe 排序
results_by_sharpe = sorted(results, key=lambda r: r["sharpe"], reverse=True)
print("\n按 Sharpe 排序 Top 5:")
print(f"{'stop_loss':>10} {'take_profit':>12} {'trail_stop':>11} {'收益':>8} {'Sharpe':>8} {'回撤':>8} {'交易':>6}")
print("-" * 80)
for r in results_by_sharpe[:5]:
    print(f"{r['stop_loss']:>10.0%} {r['take_profit']:>12.0%} {r['trailing_stop']:>11.0%} {r['total_return']:>7.2f}% {r['sharpe']:>8.3f} {r['max_drawdown']:>7.2f}% {r['trades']:>6}")

# 保存 CSV
import csv
with open("/Users/wch/Documents/stocks/reports/backtest/grid_search_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)
print("\n完整结果已保存: reports/backtest/grid_search_results.csv")
