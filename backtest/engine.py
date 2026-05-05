"""
回测引擎

逐日回放历史数据，执行策略信号，模拟成交，计算组合收益。
严格使用 point-in-time 数据，防止未来数据泄漏。
"""
import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional

import pandas as pd

from config import get_config
from data.cache import CacheManager
from data.universe import UniverseManager
from features.pipeline import build_feature_matrix
from scoring import create_scorer
from portfolio.capital import CapitalManager, OrderStatus
from portfolio.risk import RiskManager, Position
from backtest.simulator import TradeSimulator
from backtest.metrics import calc_metrics, format_metrics
from features.market_regime import MarketRegime
from features.dynamic_weights import get_dynamic_weights
from features.feature_cache import FeatureCache
from scoring import create_scorer

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    code: str
    name: str
    action: str        # "buy" | "sell"
    trade_date: str
    price: float
    shares: int
    amount: float      # 实际金额（含手续费）
    cost: float        # 交易成本
    reason: str = ""


class BacktestEngine:
    """
    回测引擎。

    用法:
        engine = BacktestEngine()
        result = engine.run(start_date="2025-01-01", end_date="2025-12-31")
        engine.save_report(result, "reports/backtest/bt_2025.md")
    """

    def __init__(self, capital: Optional[float] = None):
        self.cache = CacheManager()
        self.universe = UniverseManager(self.cache)
        self.scorer = create_scorer()
        self.capital_mgr = CapitalManager()
        self.risk_mgr = RiskManager()
        self.simulator = TradeSimulator()
        self.cfg = get_config()
        port_cfg = self.cfg.get("portfolio", {})
        self.target_positions = port_cfg.get("target_positions", 6)
        self.max_positions = port_cfg.get("max_positions", 10)
        self.min_cash_reserve_pct = port_cfg.get("min_cash_reserve_pct", 0.10)

        if capital:
            self.capital_mgr.total = capital

    def run(
        self,
        start_date: str,
        end_date: str,
    ) -> dict:
        """
        执行回测，返回结果字典。

        参数:
            start_date: 回测开始日期（YYYY-MM-DD）
            end_date: 回测结束日期（YYYY-MM-DD）
        """
        logger.info(f"Backtest: {start_date} → {end_date}")

        # 获取回测区间内的交易日序列
        trading_days = self._get_trading_days(start_date, end_date)
        if not trading_days:
            raise ValueError(f"No trading days found in [{start_date}, {end_date}]")

        logger.info(f"Trading days: {len(trading_days)}")

        # 特征缓存状态
        try:
            feature_cache = FeatureCache()
            cache_stats = feature_cache.stats()
            for cat, stat in cache_stats.items():
                cached_days = sum(1 for d in trading_days if feature_cache.exists(d, cat))
                logger.info(
                    f"Cache '{cat}': {cached_days}/{len(trading_days)} days, "
                    f"ver={stat['version']}, size={stat['total_size_mb']}MB"
                )
        except Exception as e:
            logger.debug(f"Feature cache stats unavailable: {e}")

        # 初始状态
        cash = self.capital_mgr.total
        initial_capital = cash
        positions: dict[str, Position] = {}  # code → Position
        trades: list[Trade] = []
        portfolio_values: dict[str, float] = {}  # date → total value
        score_history: dict[str, list[float]] = {}  # code → 近N日评分（用于连续确认）
        last_reduce_date: dict[str, str] = {}  # code → 上次减仓日期（减仓冷却）
        stop_loss_cooldown: dict[str, int] = {}  # code → 硬止损后剩余冷却交易日
        account_stop_loss_triggered = False
        prev_weights_key: Optional[str] = None
        top_n = self.cfg["scoring"]["top_n"]
        REDUCE_CONFIRM_DAYS = 2   # 连续N日评分 < 阈值才减仓（从3降至2，更快响应）
        REDUCE_COOLDOWN_DAYS = 5  # 减仓后至少等N个交易日才能再次减仓
        # 单股最大仓位（防止过度集中）
        max_per_stock = self.capital_mgr.total * self.capital_mgr.max_position_pct

        # 基准（沪深300）日收益
        benchmark_returns = self._load_benchmark(start_date, end_date)

        for i, trade_date in enumerate(trading_days):
            logger.debug(f"Processing {trade_date} ({i+1}/{len(trading_days)})")

            # 冷却期递减
            for code in list(stop_loss_cooldown.keys()):
                stop_loss_cooldown[code] -= 1
                if stop_loss_cooldown[code] <= 0:
                    del stop_loss_cooldown[code]

            # 市场环境判断（point-in-time）
            regime = MarketRegime().detect_at_date(trade_date)
            weights = get_dynamic_weights(regime)
            weights_key = f"{weights['rule']:.2f}_{weights['lgbm']:.2f}_{weights.get('quality', 0):.2f}"
            if weights_key != prev_weights_key:
                self.scorer = create_scorer(weights)
                prev_weights_key = weights_key

            # 根据市场环境调整资金使用率
            bear_util = self.cfg.get("portfolio", {}).get("bear_utilization", 0.30)
            if regime == "bear":
                effective_utilization = bear_util  # 熊市降低仓位而非空仓
            elif regime == "sideways":
                effective_utilization = 0.50
            else:
                effective_utilization = self.capital_mgr.max_utilization

            # 预检查：更新持仓最高价，判断是否有硬止损/止盈信号（决定是否需要全市场计算）
            if account_stop_loss_triggered:
                slots_needed = 0
            else:
                slots_needed = max(0, self.target_positions - len(positions))

            has_hard_sell = False
            for code, pos in list(positions.items()):
                current_price = self._get_close_price(code, trade_date)
                if current_price is None:
                    continue
                # 更新最高价（跟踪止损用）
                if current_price > pos.highest_price:
                    positions[code].highest_price = current_price
                pnl_pct = (current_price - pos.cost_price) / pos.cost_price
                if pnl_pct <= self.risk_mgr.stop_loss_pct or pnl_pct >= self.risk_mgr.take_profit_pct:
                    has_hard_sell = True
                trailing_stop_min_profit = self.cfg["capital"].get("trailing_stop_min_profit", 0.05)
                trailing_stop_pct = self.cfg["capital"].get("trailing_stop_pct", 0.12)
                if (pnl_pct >= trailing_stop_min_profit and pos.highest_price > 0
                        and current_price < pos.highest_price * (1 - trailing_stop_pct)):
                    has_hard_sell = True

            # 只有当需要买入、有硬卖出信号、或无持仓时才计算全市场
            need_full_market = slots_needed > 0 or has_hard_sell or len(positions) == 0

            if need_full_market:
                # 1. 获取当日可用股票池（使用截止该日的数据）
                universe_df = self.universe.get_universe(as_of_date=trade_date)
                codes = universe_df["code"].tolist()
                name_map = dict(zip(universe_df["code"], universe_df["name"]))

                # 2. 计算特征（仅用 trade_date 前的数据）
                stock_features, market_features = build_feature_matrix(
                    codes, self.cache, as_of_date=trade_date
                )
            else:
                # 只计算持仓股票特征（用于评分减仓），跳过 universe 和全市场特征
                codes = list(positions.keys())
                name_map = {pos.code: pos.name for pos in positions.values()}
                stock_features, market_features = build_feature_matrix(
                    codes, self.cache, as_of_date=trade_date
                )

            if len(stock_features) == 0:
                portfolio_values[trade_date] = self._calc_portfolio_value(
                    cash, positions, trade_date
                )
                continue

            # 3. 评分
            scores = self.scorer.score(stock_features)
            if scores.empty:
                portfolio_values[trade_date] = self._calc_portfolio_value(
                    cash, positions, trade_date
                )
                continue

            # 加上市场情绪调整
            sentiment_adj = market_features.get("market_sentiment_score", 0)
            scores = (scores + sentiment_adj * 0.3).clip(-10, 10)

            # 更新评分历史（用于连续信号确认）
            for code in list(positions.keys()):
                s = float(scores.get(code, 0))
                if code not in score_history:
                    score_history[code] = []
                score_history[code].append(s)
                if len(score_history[code]) > REDUCE_CONFIRM_DAYS:
                    score_history[code].pop(0)

            # 4. 检查持仓止损/止盈
            MIN_TRADE_VALUE = 500  # 低于此金额的交易跳过（避免无意义微量操作）
            for code, pos in list(positions.items()):
                current_price = self._get_close_price(code, trade_date)
                if current_price is None:
                    continue

                current_score = float(scores.get(code, 0))

                # 连续N日均偏负才允许reduce（评分必须连续确认）
                hist = score_history.get(code, [current_score])
                confirmed_negative = (
                    len(hist) >= REDUCE_CONFIRM_DAYS
                    and all(s < -2.0 for s in hist)
                )
                # 极端负分（<-5）无需等待确认，直接触发
                extreme_negative = current_score < -6.0
                effective_score = current_score if (confirmed_negative or extreme_negative) else 0.0

                action, reason = self.risk_mgr.check_position(
                    pos, current_price, effective_score, trade_date
                )

                if action in ("sell", "reduce"):
                    # 减仓冷却：非全清操作需检查冷却期（硬止损/止盈不受限制）
                    if action == "reduce":
                        last_red = last_reduce_date.get(code)
                        if last_red:
                            # 用交易日索引计算间隔
                            try:
                                last_idx = trading_days.index(last_red)
                                curr_idx = trading_days.index(trade_date)
                                if curr_idx - last_idx < REDUCE_COOLDOWN_DAYS:
                                    continue  # 冷却期内跳过
                            except ValueError:
                                pass

                    next_open = self._get_next_open_price(code, trade_date)
                    sell_price = self.simulator.sell_price(next_open if next_open is not None else current_price)

                    # reduce时：不足1手则直接全清；否则减至1/3（卖出约66%）
                    if action == "reduce" and pos.shares <= 100:
                        action = "sell"
                        reason = f"持仓不足1手，改为全清（{reason}）"

                    shares_to_sell = pos.shares if action == "sell" else (pos.shares * 2 // 3 // 100) * 100

                    # 减仓量为0时跳过（防止无效交易）
                    if shares_to_sell <= 0:
                        if action == "sell":
                            del positions[code]
                        continue

                    # 交易金额太小时跳过
                    trade_value = sell_price * shares_to_sell
                    if trade_value < MIN_TRADE_VALUE:
                        if action == "sell":
                            del positions[code]
                        continue

                    proceeds = self.simulator.sell_proceeds(sell_price, shares_to_sell)
                    cost = self.simulator.transaction_cost(sell_price, shares_to_sell, is_buy=False)

                    cash += proceeds
                    if action == "sell":
                        del positions[code]
                        if code in last_reduce_date:
                            del last_reduce_date[code]
                        # 硬止损后加入冷却期（30个交易日），防止反复接飞刀
                        if "止损" in reason:
                            stop_loss_cooldown[code] = 30
                    else:
                        positions[code].shares -= shares_to_sell
                        last_reduce_date[code] = trade_date  # 记录减仓时间
                        # 梯度止盈：更新已触发档位（防止同档位重复触发）
                        from portfolio.risk import TAKE_PROFIT_TIERS
                        pnl_pct = (sell_price - pos.cost_price) / pos.cost_price
                        for tier_idx, (threshold, _, _) in enumerate(TAKE_PROFIT_TIERS, start=1):
                            if pnl_pct >= threshold:
                                positions[code].profit_tier = max(positions[code].profit_tier, tier_idx)
                                break
                        # 减仓后不足1手时清仓
                        if positions[code].shares < 100:
                            del positions[code]
                            if code in last_reduce_date:
                                del last_reduce_date[code]

                    trades.append(Trade(
                        code=code, name=pos.name, action=action,
                        trade_date=trade_date, price=sell_price,
                        shares=shares_to_sell, amount=proceeds, cost=cost, reason=reason,
                    ))

            # 5. 生成买入信号（按目标仓位数动态分配资金）
            if account_stop_loss_triggered:
                slots_needed = 0
            else:
                slots_needed = max(0, self.target_positions - len(positions))
            if slots_needed <= 0 or len(positions) >= self.max_positions:
                portfolio_values[trade_date] = self._calc_portfolio_value(
                    cash, positions, trade_date
                )
                # 账户级止损检查（仅在有持仓或现金变化的日子）
                current_total = portfolio_values[trade_date]
                total_pnl_pct = (current_total - initial_capital) / initial_capital
                if total_pnl_pct <= self.cfg["capital"]["account_stop_loss"]:
                    if not account_stop_loss_triggered:
                        logger.warning(f"Account stop-loss triggered at {trade_date}: {total_pnl_pct:.2%}")
                        account_stop_loss_triggered = True
                continue

            # 根据市场环境计算可用资金（遵守 max_utilization）
            max_deployable = self.capital_mgr.total * effective_utilization
            min_reserve = self.capital_mgr.total - max_deployable
            deployable_cash = max(0, cash - min_reserve)
            per_slot_budget = deployable_cash / slots_needed if slots_needed > 0 else 0

            top_scores = scores.nlargest(top_n * 2)
            price_map = {
                code: self._get_next_open_price(code, trade_date)
                for code in top_scores.index
            }
            # 次日开盘价获取不到时回退到当日收盘价
            for code in list(price_map.keys()):
                if price_map[code] is None:
                    close_price = self._get_close_price(code, trade_date)
                    if close_price is not None:
                        price_map[code] = close_price
            price_map = {k: v for k, v in price_map.items() if v is not None}

            # 临时调整 CapitalManager 的资金使用率，使 suggested_amount 正确反映市场环境
            old_utilization = self.capital_mgr.max_utilization
            self.capital_mgr.max_utilization = effective_utilization
            recs = self.capital_mgr.batch_evaluate(
                top_scores[list(price_map.keys())],
                price_map, name_map,
                {code: stock_features.loc[code].to_dict() for code in stock_features.index if code in price_map},
            )
            self.capital_mgr.max_utilization = old_utilization

            buy_count = 0
            for rec in recs:
                if buy_count >= slots_needed:
                    break
                if len(positions) >= self.max_positions:
                    break
                if rec.code in positions:
                    continue  # 已持仓
                if rec.code in stop_loss_cooldown:
                    continue  # 止损冷却期内跳过
                if rec.status not in (OrderStatus.BUYABLE, OrderStatus.WARN_EXPENSIVE):
                    continue

                buy_price = self.simulator.buy_price(rec.current_price)
                # rec.current_price 已由 price_map 提供，在可能的情况下已是次日开盘价

                # 使用 CapitalManager 建议的仓位金额（已反映评分档位和市场环境）
                tier_budget = rec.suggested_amount if rec.suggested_amount > 0 else per_slot_budget
                slot_budget = min(tier_budget, max_per_stock)
                raw_shares = slot_budget / buy_price
                suggested_shares = max(100, int(raw_shares / 100) * 100)

                # 确保不超过可用现金
                total_cost = self.simulator.buy_cost(buy_price, suggested_shares)
                if total_cost > cash - min_reserve:
                    # 尝试缩减到能买得起的量
                    max_affordable = int((cash - min_reserve) / buy_price / 100) * 100
                    if max_affordable < 100:
                        continue
                    suggested_shares = max_affordable
                    total_cost = self.simulator.buy_cost(buy_price, suggested_shares)

                if total_cost > cash:
                    continue

                cash -= total_cost
                positions[rec.code] = Position(
                    code=rec.code, name=rec.name,
                    cost_price=buy_price, shares=suggested_shares,
                    buy_date=trade_date,
                    highest_price=buy_price,
                )
                trades.append(Trade(
                    code=rec.code, name=rec.name, action="buy",
                    trade_date=trade_date, price=buy_price,
                    shares=suggested_shares, amount=total_cost,
                    cost=total_cost - buy_price * suggested_shares,
                    reason=f"评分 {rec.score:.1f}",
                ))
                buy_count += 1

            # 6. 记录当日组合价值
            portfolio_values[trade_date] = self._calc_portfolio_value(
                cash, positions, trade_date
            )
            # 账户级止损检查
            current_total = portfolio_values[trade_date]
            total_pnl_pct = (current_total - initial_capital) / initial_capital
            if total_pnl_pct <= self.cfg["capital"]["account_stop_loss"]:
                if not account_stop_loss_triggered:
                    logger.warning(f"Account stop-loss triggered at {trade_date}: {total_pnl_pct:.2%}")
                    account_stop_loss_triggered = True

        # 7. 计算绩效指标
        pv_series = pd.Series(portfolio_values)
        port_returns = pv_series.pct_change().dropna()
        metrics = calc_metrics(port_returns, benchmark_returns)

        return {
            "start_date": start_date,
            "end_date": end_date,
            "initial_capital": self.capital_mgr.total,
            "final_value": pv_series.iloc[-1] if len(pv_series) > 0 else self.capital_mgr.total,
            "portfolio_values": portfolio_values,
            "trades": trades,
            "metrics": metrics,
            "scorer_name": self.scorer.name(),
        }

    def save_report(self, result: dict, output_path: str):
        """将回测结果写入 Markdown 文件"""
        from report.backtest_report import generate_backtest_report
        generate_backtest_report(result, output_path)
        logger.info(f"Backtest report saved: {output_path}")

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------

    def _get_trading_days(self, start_date: str, end_date: str) -> list[str]:
        """获取区间内的交易日列表（从任意已缓存股票的日线数据推断）"""
        cached = self.cache.get_cached_codes()
        if not cached:
            return []

        # 用第一个有数据的股票的日期序列
        for code in cached[:5]:
            df = self.cache.load_daily(code, start_date=start_date, end_date=end_date)
            if df is not None and len(df) > 0:
                return sorted(df["trade_date"].unique().tolist())

        return []

    def _get_close_price(self, code: str, trade_date: str) -> Optional[float]:
        """获取指定日期的收盘价"""
        df = self.cache.load_daily(code, start_date=trade_date, end_date=trade_date)
        if df is None or len(df) == 0:
            return None
        return float(df["close"].iloc[-1])

    def _get_next_open_price(self, code: str, trade_date: str) -> Optional[float]:
        """获取指定日期次日的开盘价（若不存在则返回 None）"""
        end_dt = (date.fromisoformat(trade_date) + timedelta(days=7)).isoformat()
        df = self.cache.load_daily(code, start_date=trade_date, end_date=end_dt)
        if df is None or len(df) == 0:
            return None
        df = df.sort_values("trade_date")
        future = df[df["trade_date"] > trade_date]
        if len(future) == 0:
            return None
        return float(future["open"].iloc[0])

    def _calc_portfolio_value(
        self, cash: float, positions: dict, trade_date: str
    ) -> float:
        """计算当日组合总价值"""
        total = cash
        for code, pos in positions.items():
            price = self._get_close_price(code, trade_date)
            if price:
                total += price * pos.shares
            else:
                total += pos.cost_price * pos.shares  # 无数据时用成本价代替
        return round(total, 2)

    def _load_benchmark(
        self, start_date: str, end_date: str
    ) -> Optional[pd.Series]:
        """加载基准（沪深300）日收益率"""
        benchmark_code = self.cfg["backtest"]["benchmark"].replace("sh", "")
        df = self.cache.load_daily(benchmark_code, start_date=start_date, end_date=end_date)
        if df is None or len(df) == 0:
            return None
        df = df.sort_values("trade_date").set_index("trade_date")
        return df["close"].pct_change().dropna()
