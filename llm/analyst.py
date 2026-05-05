"""
股票分析师 — LLM 调用封装

管理所有与 LLM 交互的 prompt，将量化信号转化为自然语言分析。
"""
import logging
from typing import Optional

from llm.factory import LLMFactory
from portfolio.capital import StockRecommendation, OrderStatus

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """你是一位专业的A股投资分析师，擅长结合量化信号和基本面进行综合分析。
你的分析需要：
1. 客观、简洁，避免过度乐观或悲观
2. 给出明确的操作建议（买入/持有/减仓/卖出）
3. 指出主要风险
4. 语言专业但易于理解
5. 所有分析仅供参考，不构成投资建议"""


class StockAnalyst:
    """LLM 驱动的股票分析师"""

    def __init__(self, provider: Optional[str] = None):
        self.llm = LLMFactory.create(provider) if provider else LLMFactory.get_default()

    def analyze_stock(
        self,
        rec: StockRecommendation,
        market_sentiment_score: float = 0,
    ) -> str:
        """
        对单只推荐股票生成 LLM 分析摘要。
        """
        feat = rec.features
        prompt = f"""
请对以下股票进行简要分析（200字以内）：

**股票：{rec.name}（{rec.code}）**
**综合评分：{rec.score:.1f}/10**
**建议操作：{'买入' if rec.status == OrderStatus.BUYABLE else '关注（需注意资金）'}**
**建议仓位：{rec.suggested_position_pct:.0%}（约 ¥{rec.suggested_amount:,.0f}）**

**关键量化指标：**
- 均线趋势：{'多头排列' if feat.get('ma_bull_count', 0) >= 2 else '趋势一般'}（MA多头计数：{feat.get('ma_bull_count', '-')}）
- RSI：{feat.get('rsi', 'N/A'):.1f if isinstance(feat.get('rsi'), float) else 'N/A'}
- MACD：{'金叉看涨' if feat.get('macd_golden', 0) else '偏空'}
- 量价信号：{['看空', '中性', '看多'][int(feat.get('price_volume_signal', 0)) + 1]}
- 5日涨幅：{feat.get('mom_5d', 0)*100:.1f if isinstance(feat.get('mom_5d'), float) else 'N/A'}%
- 20日涨幅：{feat.get('mom_20d', 0)*100:.1f if isinstance(feat.get('mom_20d'), float) else 'N/A'}%
- PE估值：{feat.get('pe_ttm', 'N/A'):.1f if isinstance(feat.get('pe_ttm'), float) else 'N/A'}
- ROE：{feat.get('roe', 'N/A'):.1f if isinstance(feat.get('roe'), float) else 'N/A'}%

**市场情绪：**{'偏多' if market_sentiment_score > 0.5 else '偏空' if market_sentiment_score < -0.5 else '中性'}（得分：{market_sentiment_score:.2f}）

请给出：1）技术面简评 2）基本面简评 3）操作建议和主要风险
"""
        try:
            return self.llm.simple_chat(prompt, _SYSTEM_PROMPT)
        except Exception as e:
            logger.warning(f"LLM analysis failed for {rec.code}: {e}")
            return self._fallback_analysis(rec)

    def generate_market_overview(
        self,
        date_str: str,
        market_features: dict,
        top_recs: list[StockRecommendation],
    ) -> str:
        """
        生成每日市场概览段落。
        """
        nb_net = market_features.get("northbound_net", 0) or 0
        ad_ratio = market_features.get("advance_decline", 0.5) or 0.5
        sentiment_score = market_features.get("market_sentiment_score", 0)

        top_names = "、".join([f"{r.name}({r.code})" for r in top_recs[:5]])

        prompt = f"""
请为 {date_str} 的A股市场生成日报开头的市场概览段落（150字以内）。

数据：
- 市场情绪综合得分：{sentiment_score:.2f}（范围-3到+3，正数偏多）
- 北向资金净流入：{nb_net/1e8:.1f}亿元
- 涨跌比：{ad_ratio:.1%}（超过50%为上涨家数更多）
- 今日重点关注：{top_names}

请给出简洁的市场概述和当日操作基调。
"""
        try:
            return self.llm.simple_chat(prompt, _SYSTEM_PROMPT)
        except Exception as e:
            logger.warning(f"LLM market overview failed: {e}")
            return f"市场情绪得分：{sentiment_score:.2f}，北向资金净流入 {nb_net/1e8:.1f} 亿元，涨跌比 {ad_ratio:.1%}。"

    def generate_risk_summary(
        self, date_str: str, market_features: dict
    ) -> str:
        """生成风险提示段落"""
        sentiment_score = market_features.get("market_sentiment_score", 0)

        prompt = f"""
请为 {date_str} 生成A股投资风险提示（100字以内，3条以内）。
当前市场情绪得分：{sentiment_score:.2f}（范围-3到+3）

请重点提示：1）当前市场环境下的主要风险 2）操作注意事项
"""
        try:
            return self.llm.simple_chat(prompt, _SYSTEM_PROMPT)
        except Exception as e:
            logger.warning(f"LLM risk summary failed: {e}")
            return "请关注市场波动风险，严格执行止损纪律，控制整体仓位。"

    @staticmethod
    def _fallback_analysis(rec: StockRecommendation) -> str:
        """LLM 失败时的规则备用分析"""
        feat = rec.features
        lines = []
        if feat.get("ma_bull_count", 0) >= 2:
            lines.append("均线多头排列，趋势向上")
        if feat.get("rsi", 50) < 35:
            lines.append("RSI 偏低，存在超卖修复机会")
        elif feat.get("rsi", 50) > 65:
            lines.append("RSI 偏高，注意获利回吐风险")
        if feat.get("macd_golden", 0):
            lines.append("MACD 金叉，动能转正")
        if feat.get("price_volume_signal", 0) > 0:
            lines.append("量价配合良好")
        lines.append(f"综合评分 {rec.score:.1f}，建议仓位 {rec.suggested_position_pct:.0%}。")
        return "；".join(lines)
