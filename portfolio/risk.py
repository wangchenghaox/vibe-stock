"""
风控模块

持仓管理和止损/止盈判断。
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from config import get_config

logger = logging.getLogger(__name__)

# 最小持仓天数（自然日），期间内只触发硬止损，不触发评分减仓
MIN_HOLD_CALENDAR_DAYS = 14

# 梯度止盈档位：(浮盈阈值, 卖出比例)
# 浮盈≥10%减1/3；浮盈≥20%再减1/2；浮盈≥35%全清
TAKE_PROFIT_TIERS = []  # 不使用梯度止盈，改用固定止盈

# 固定止盈线从配置读取，不再硬编码
# TAKE_PROFIT_PCT = 0.20  # 已改为从 config 读取

# 跟踪止损：浮盈超过5%后激活，从最高价回撤超过12%则全清
# 只在已有浮盈时激活（避免本金损失扩大）
TRAILING_STOP_PCT = 0.12
TRAILING_STOP_MIN_PROFIT = 0.05  # 至少浮盈5%才激活跟踪止损


@dataclass
class Position:
    code: str
    name: str
    cost_price: float      # 持仓成本价
    shares: int            # 持仓股数
    buy_date: str          # 买入日期
    highest_price: float = field(default=0.0)  # 持仓期间最高价（跟踪止损用）
    profit_tier: int = field(default=0)        # 已触发的梯度止盈档位（0=未触发）


class RiskManager:
    """风险管理器"""

    def __init__(self):
        cfg = get_config()["capital"]
        self.stop_loss_pct = cfg["stop_loss_pct"]       # 默认 -8%
        self.take_profit_pct = cfg.get("take_profit_pct", 0.15)  # 默认 +15%
        # 跟踪止损参数从 config 读取（便于回测优化）
        global TRAILING_STOP_PCT, TRAILING_STOP_MIN_PROFIT
        if TRAILING_STOP_PCT is None:
            TRAILING_STOP_PCT = cfg.get("trailing_stop_pct", 0.12)
        if TRAILING_STOP_MIN_PROFIT is None:
            TRAILING_STOP_MIN_PROFIT = cfg.get("trailing_stop_min_profit", 0.05)

    def check_position(
        self,
        pos: Position,
        current_price: float,
        current_score: float,
        trade_date: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        检查持仓是否触发止损/止盈/减仓。

        返回:
            (action, reason)
            action: "hold" | "reduce" | "sell"
        """
        if pos.cost_price <= 0:
            return "hold", ""

        pnl_pct = (current_price - pos.cost_price) / pos.cost_price

        # ------ 止损 ------
        if pnl_pct <= self.stop_loss_pct:
            return "sell", f"触发止损：浮亏 {pnl_pct:.1%}（止损线 {self.stop_loss_pct:.1%}）"

        # ------ 固定止盈 ------
        if pnl_pct >= self.take_profit_pct:
            return "sell", f"触发止盈：浮盈 {pnl_pct:.1%}（止盈线 {self.take_profit_pct:.0%}）"

        # ------ 跟踪止损（仅在浮盈超过阈值后激活） ------
        if (pnl_pct >= TRAILING_STOP_MIN_PROFIT and pos.highest_price > 0
                and current_price < pos.highest_price * (1 - TRAILING_STOP_PCT)):
            drawdown = (current_price - pos.highest_price) / pos.highest_price
            return "sell", f"触发跟踪止损：从最高价回撤 {drawdown:.1%}"

        # ------ 最小持仓期：不触发评分减仓 ------
        if trade_date and pos.buy_date:
            try:
                hold_days = (
                    datetime.strptime(trade_date, "%Y-%m-%d")
                    - datetime.strptime(pos.buy_date, "%Y-%m-%d")
                ).days
                if hold_days < MIN_HOLD_CALENDAR_DAYS:
                    return "hold", ""
            except ValueError:
                pass

        # ------ 评分减仓 ------
        if current_score < -2.0:
            return "reduce", f"评分持续偏负（{current_score:.1f}），建议减仓"

        return "hold", ""
