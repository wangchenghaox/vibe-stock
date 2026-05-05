"""
回测指标计算
"""
from typing import Optional

import numpy as np
import pandas as pd


def calc_metrics(
    returns: pd.Series,           # 日度收益率序列
    benchmark_returns: Optional[pd.Series] = None,
    risk_free_rate: float = 0.02,  # 年化无风险利率
) -> dict:
    """
    计算回测绩效指标。

    参数:
        returns: index=date, value=日度收益率（非累计）
        benchmark_returns: 基准日度收益率
        risk_free_rate: 年化无风险利率
    """
    if len(returns) == 0:
        return {}

    trading_days = 252
    rf_daily = (1 + risk_free_rate) ** (1 / trading_days) - 1

    # 累计收益
    cum_returns = (1 + returns).cumprod()
    total_return = cum_returns.iloc[-1] - 1

    # 年化收益
    n_days = len(returns)
    annual_return = (1 + total_return) ** (trading_days / n_days) - 1

    # 最大回撤
    rolling_max = cum_returns.cummax()
    drawdown = (cum_returns - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    # Sharpe 比率
    excess = returns - rf_daily
    sharpe = (
        excess.mean() / excess.std() * np.sqrt(trading_days)
        if excess.std() > 0 else 0
    )

    # Calmar 比率
    calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

    # 胜率
    win_rate = (returns > 0).mean()

    # 盈亏比
    gains = returns[returns > 0]
    losses = returns[returns < 0]
    profit_loss_ratio = (
        gains.mean() / abs(losses.mean())
        if len(losses) > 0 and losses.mean() != 0 else np.nan
    )

    result = {
        "total_return": round(total_return, 4),
        "annual_return": round(annual_return, 4),
        "max_drawdown": round(max_drawdown, 4),
        "sharpe_ratio": round(sharpe, 3),
        "calmar_ratio": round(calmar, 3),
        "win_rate": round(win_rate, 4),
        "profit_loss_ratio": round(profit_loss_ratio, 3) if not np.isnan(profit_loss_ratio) else None,
        "n_days": n_days,
    }

    # 相对基准
    if benchmark_returns is not None and len(benchmark_returns) > 0:
        # 对齐日期
        aligned = returns.align(benchmark_returns, join="inner")
        port_r, bench_r = aligned

        bench_cum = (1 + bench_r).cumprod()
        bench_total = bench_cum.iloc[-1] - 1
        alpha = total_return - bench_total

        # Beta
        cov = np.cov(port_r, bench_r)
        beta = cov[0][1] / cov[1][1] if cov[1][1] != 0 else 0

        # 信息比率
        active_r = port_r - bench_r
        ir = (
            active_r.mean() / active_r.std() * np.sqrt(trading_days)
            if active_r.std() > 0 else 0
        )

        result.update({
            "benchmark_return": round(bench_total, 4),
            "alpha": round(alpha, 4),
            "beta": round(beta, 3),
            "information_ratio": round(ir, 3),
        })

    return result


def format_metrics(metrics: dict) -> str:
    """格式化指标为可读字符串"""
    lines = [
        f"| 总收益率        | {metrics.get('total_return', 0):.2%} |",
        f"| 年化收益率      | {metrics.get('annual_return', 0):.2%} |",
        f"| 最大回撤        | {metrics.get('max_drawdown', 0):.2%} |",
        f"| Sharpe 比率     | {metrics.get('sharpe_ratio', 0):.3f} |",
        f"| Calmar 比率     | {metrics.get('calmar_ratio', 0):.3f} |",
        f"| 胜率            | {metrics.get('win_rate', 0):.2%} |",
    ]
    if "benchmark_return" in metrics:
        lines += [
            f"| 基准收益率      | {metrics.get('benchmark_return', 0):.2%} |",
            f"| 超额收益 Alpha  | {metrics.get('alpha', 0):.2%} |",
            f"| Beta            | {metrics.get('beta', 0):.3f} |",
            f"| 信息比率        | {metrics.get('information_ratio', 0):.3f} |",
        ]
    return "\n".join(lines)
