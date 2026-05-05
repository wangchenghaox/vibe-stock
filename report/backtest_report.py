"""
回测报告生成器
"""
import logging
from pathlib import Path
from typing import Optional

from backtest.metrics import format_metrics

logger = logging.getLogger(__name__)


def generate_backtest_report(result: dict, output_path: str):
    """将回测结果写入 Markdown 文件"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    trades = result.get("trades", [])
    metrics = result.get("metrics", {})
    pv = result.get("portfolio_values", {})
    initial = result.get("initial_capital", 0)
    final = result.get("final_value", 0)
    scorer_name = result.get("scorer_name", "unknown")

    lines = [
        f"# 回测报告",
        f"",
        f"**回测区间：** {result['start_date']} → {result['end_date']}",
        f"**初始资金：** ¥{initial:,.0f}",
        f"**最终价值：** ¥{final:,.0f}",
        f"**评分器：** {scorer_name}",
        f"",
        "---",
        "",
        "## 绩效指标",
        "",
        "| 指标 | 数值 |",
        "|------|------|",
        format_metrics(metrics),
        "",
        "---",
        "",
        "## 资金曲线",
        "",
        "> 以下为每日组合价值（节选）",
        "",
    ]

    # 资金曲线表格（每5个交易日取一个点）
    if pv:
        pv_items = list(pv.items())
        step = max(1, len(pv_items) // 20)  # 最多显示20行
        lines += ["| 日期 | 组合价值 | 相对初始 |", "|------|---------|---------|"]
        for dt, val in pv_items[::step]:
            rel = (val / initial - 1)
            lines.append(f"| {dt} | ¥{val:,.0f} | {rel:+.2%} |")
        lines.append("")

    lines += [
        "---",
        "",
        "## 交易记录",
        "",
        f"共 {len(trades)} 笔交易",
        "",
        "| 日期 | 股票 | 操作 | 价格 | 股数 | 金额 | 原因 |",
        "|------|------|------|------|------|------|------|",
    ]

    for t in trades:
        action_str = {"buy": "买入", "sell": "卖出", "reduce": "减仓"}.get(t.action, t.action)
        lines.append(
            f"| {t.trade_date} | {t.name}({t.code}) | {action_str} | "
            f"¥{t.price:.2f} | {t.shares}股 | ¥{t.amount:,.0f} | {t.reason} |"
        )

    lines += ["", "---", "", "> 回测结果仅供策略验证参考，历史表现不代表未来收益。"]

    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Backtest report saved: {output_path}")
