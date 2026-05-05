"""
成交模拟器

模拟买入/卖出成交，考虑滑点和手续费。
"""
from config import get_config


class TradeSimulator:
    """成交模拟，用于回测"""

    def __init__(self):
        cfg = get_config()["backtest"]
        self.commission_rate = cfg["commission_rate"]   # 手续费率（双边）
        self.stamp_duty = cfg["stamp_duty"]             # 印花税（卖出）
        self.slippage = cfg["slippage"]                 # 滑点

    def buy_price(self, open_price: float) -> float:
        """模拟买入价（次日开盘 + 滑点）"""
        return round(open_price * (1 + self.slippage), 3)

    def sell_price(self, open_price: float) -> float:
        """模拟卖出价（次日开盘 - 滑点）"""
        return round(open_price * (1 - self.slippage), 3)

    def buy_cost(self, price: float, shares: int) -> float:
        """买入总成本（含手续费）"""
        amount = price * shares
        fee = max(5.0, amount * self.commission_rate)  # 最低5元
        return round(amount + fee, 2)

    def sell_proceeds(self, price: float, shares: int) -> float:
        """卖出净收入（扣除手续费和印花税）"""
        amount = price * shares
        fee = max(5.0, amount * self.commission_rate)
        stamp = amount * self.stamp_duty
        return round(amount - fee - stamp, 2)

    def transaction_cost(self, price: float, shares: int, is_buy: bool) -> float:
        """计算交易成本"""
        amount = price * shares
        fee = max(5.0, amount * self.commission_rate)
        if is_buy:
            return fee
        return fee + amount * self.stamp_duty
