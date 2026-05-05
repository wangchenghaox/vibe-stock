"""
资金管理与仓位建议

根据评分和配置计算：
1. 股票是否在资金能力范围内（买得起）
2. 建议仓位大小
3. 订单状态（可买/仅警告/过滤）
"""
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import pandas as pd

from config import get_config

logger = logging.getLogger(__name__)


class OrderStatus(Enum):
    BUYABLE = "buyable"           # 正常推荐
    WARN_EXPENSIVE = "warn"       # 可买但超出单股预算（仅买1手，提示）
    SKIP_TOO_EXPENSIVE = "skip"   # 买1手超过总资金，过滤
    SKIP_LOW_SCORE = "skip_score" # 分数不足
    SKIP_NO_DATA = "skip_data"    # 数据缺失


@dataclass
class StockRecommendation:
    code: str
    name: str
    score: float
    status: OrderStatus
    current_price: float
    min_buy_amount: float          # 买1手所需金额
    suggested_position_pct: float  # 建议仓位占比
    suggested_amount: float        # 建议投入金额（元）
    suggested_shares: int          # 建议买入股数（100股倍数）
    tier: str                      # high / medium / low
    warning_msg: str = ""
    features: dict = field(default_factory=dict)  # 供报告使用的关键特征快照


class CapitalManager:
    """资金管理器"""

    def __init__(self):
        cfg = get_config()["capital"]
        self.total = cfg["total"]
        self.max_position_pct = cfg["max_position_pct"]
        self.max_utilization = cfg.get("max_utilization", 1.0)
        self.min_order_value = cfg["min_order_value"]
        self.stop_loss_pct = cfg["stop_loss_pct"]
        self.take_profit_pct = cfg["take_profit_pct"]
        self.tiers = cfg["score_tiers"]
        self.min_score = get_config()["scoring"]["min_score_to_show"]

    @property
    def available_capital(self) -> float:
        return self.total * self.max_utilization

    def _get_tier(self, score: float) -> Optional[tuple[str, float]]:
        """根据分数确定档位，返回 (tier_name, position_pct)"""
        for tier_name in ["high", "medium", "low"]:
            t = self.tiers[tier_name]
            if score >= t["min_score"]:
                return tier_name, t["position_pct"]
        return None, 0.0

    def evaluate(
        self,
        code: str,
        name: str,
        score: float,
        current_price: float,
        features: Optional[dict] = None,
    ) -> StockRecommendation:
        """
        评估单只股票的可买性和仓位建议。
        """
        min_buy = round(current_price * 100, 2)  # 买1手（100股）

        # 分数不足 → 跳过
        if score < self.min_score:
            return StockRecommendation(
                code=code, name=name, score=score,
                status=OrderStatus.SKIP_LOW_SCORE,
                current_price=current_price,
                min_buy_amount=min_buy,
                suggested_position_pct=0, suggested_amount=0, suggested_shares=0,
                tier="none",
            )

        # 买1手超过总资金 → 直接过滤
        if min_buy > self.available_capital:
            return StockRecommendation(
                code=code, name=name, score=score,
                status=OrderStatus.SKIP_TOO_EXPENSIVE,
                current_price=current_price,
                min_buy_amount=min_buy,
                suggested_position_pct=0, suggested_amount=0, suggested_shares=0,
                tier="none",
                warning_msg=f"买1手需 ¥{min_buy:,.0f}，超过可用资金 ¥{self.available_capital:,.0f}",
            )

        tier_name, position_pct = self._get_tier(score)
        suggested_amount = self.available_capital * position_pct
        max_position_amount = self.available_capital * self.max_position_pct

        # 买1手超过单股预算 → 警告，但仍推荐（仅买1手）
        if min_buy > max_position_amount:
            warn_msg = (
                f"买1手需 ¥{min_buy:,.0f}，超出单股预算 ¥{max_position_amount:,.0f}，"
                f"建议仅买1手（¥{min_buy:,.0f}）"
            )
            return StockRecommendation(
                code=code, name=name, score=score,
                status=OrderStatus.WARN_EXPENSIVE,
                current_price=current_price,
                min_buy_amount=min_buy,
                suggested_position_pct=min_buy / self.available_capital,
                suggested_amount=min_buy,
                suggested_shares=100,
                tier=tier_name or "low",
                warning_msg=warn_msg,
                features=features or {},
            )

        # 正常：计算建议股数（向下取整到100股）
        raw_shares = suggested_amount / current_price
        suggested_shares = max(100, int(raw_shares / 100) * 100)
        actual_amount = suggested_shares * current_price

        # 再次确认不超过预算上限
        if actual_amount > max_position_amount:
            suggested_shares = int(max_position_amount / current_price / 100) * 100
            actual_amount = suggested_shares * current_price

        return StockRecommendation(
            code=code, name=name, score=score,
            status=OrderStatus.BUYABLE,
            current_price=current_price,
            min_buy_amount=min_buy,
            suggested_position_pct=position_pct,
            suggested_amount=round(actual_amount, 2),
            suggested_shares=suggested_shares,
            tier=tier_name or "low",
            features=features or {},
        )

    def batch_evaluate(
        self,
        scores: pd.Series,       # index=code, value=score
        price_map: dict,          # code → current_price
        name_map: dict,           # code → name
        features_map: Optional[dict] = None,  # code → feature dict
    ) -> list[StockRecommendation]:
        """批量评估，按评分降序排列"""
        recs = []
        for code, score in scores.items():
            price = price_map.get(code)
            if price is None or price <= 0:
                continue
            name = name_map.get(code, code)
            feat = (features_map or {}).get(code, {})
            rec = self.evaluate(code, name, float(score), float(price), feat)
            recs.append(rec)

        # 按评分降序排列（跳过的放后面）
        buyable = [r for r in recs if r.status in (OrderStatus.BUYABLE, OrderStatus.WARN_EXPENSIVE)]
        skipped = [r for r in recs if r.status not in (OrderStatus.BUYABLE, OrderStatus.WARN_EXPENSIVE)]
        buyable.sort(key=lambda r: r.score, reverse=True)

        return buyable + skipped
