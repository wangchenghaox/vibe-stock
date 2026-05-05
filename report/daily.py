"""
每日报告生成器

将评分结果、资金建议、LLM 分析整合成 Markdown 日报。
"""
import logging
from datetime import date
from pathlib import Path
from typing import Optional

from config import get_config
from portfolio.capital import StockRecommendation, OrderStatus
from llm.analyst import StockAnalyst

logger = logging.getLogger(__name__)


def generate_daily_report(
    trade_date: str,
    recommendations: list[StockRecommendation],
    market_features: dict,
    output_dir: Optional[str] = None,
    use_llm: bool = True,
    llm_provider: Optional[str] = None,
) -> str:
    """
    生成每日 Markdown 报告。

    参数:
        trade_date: 日期字符串（YYYY-MM-DD）
        recommendations: 排序好的推荐列表
        market_features: 市场情绪特征字典
        output_dir: 输出目录，None 则用配置
        use_llm: 是否调用 LLM 润色
        llm_provider: 指定 LLM provider，None 则用配置

    返回:
        报告文件路径
    """
    cfg = get_config()
    if output_dir is None:
        output_dir = cfg["report"]["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    top_n = cfg["scoring"]["top_n"]
    capital_cfg = cfg["capital"]
    total_capital = capital_cfg["total"]

    # 分类
    buyable = [r for r in recommendations if r.status == OrderStatus.BUYABLE][:top_n]
    warn = [r for r in recommendations if r.status == OrderStatus.WARN_EXPENSIVE][:5]
    skipped_expensive = [r for r in recommendations if r.status == OrderStatus.SKIP_TOO_EXPENSIVE][:3]

    # LLM 分析
    analyst = None
    market_overview = ""
    risk_summary = ""
    stock_analyses = {}

    if use_llm:
        try:
            analyst = StockAnalyst(provider=llm_provider)
            top_recs = (buyable + warn)[:5]
            market_overview = analyst.generate_market_overview(
                trade_date, market_features, top_recs
            )
            risk_summary = analyst.generate_risk_summary(trade_date, market_features)
            sentiment_score = market_features.get("market_sentiment_score", 0)
            for rec in (buyable + warn)[:8]:
                stock_analyses[rec.code] = analyst.analyze_stock(rec, sentiment_score)
        except Exception as e:
            logger.warning(f"LLM generation failed: {e}, using rule-based fallback")

    lines = _build_report(
        trade_date=trade_date,
        buyable=buyable,
        warn=warn,
        skipped_expensive=skipped_expensive,
        market_features=market_features,
        total_capital=total_capital,
        market_overview=market_overview,
        risk_summary=risk_summary,
        stock_analyses=stock_analyses,
        analyst_name=analyst.llm.name() if analyst else "规则",
    )

    content = "\n".join(lines)
    output_path = Path(output_dir) / f"{trade_date}.md"
    output_path.write_text(content, encoding="utf-8")
    logger.info(f"Daily report saved: {output_path}")
    return str(output_path)


def _build_report(
    trade_date: str,
    buyable: list[StockRecommendation],
    warn: list[StockRecommendation],
    skipped_expensive: list[StockRecommendation],
    market_features: dict,
    total_capital: float,
    market_overview: str,
    risk_summary: str,
    stock_analyses: dict,
    analyst_name: str,
) -> list[str]:
    sentiment_score = market_features.get("market_sentiment_score", 0)
    nb_net = market_features.get("northbound_net") or 0
    ad_ratio = market_features.get("advance_decline") or 0.5
    sentiment_label = (
        "偏多 📈" if sentiment_score > 0.5 else
        "偏空 📉" if sentiment_score < -0.5 else
        "中性 ➡️"
    )

    lines = [
        f"# A股投资日报 {trade_date}",
        "",
        f"> 分析模型：{analyst_name} | 总资金：¥{total_capital:,.0f}",
        "",
        "---",
        "",
        "## 市场概览",
        "",
        f"| 指标 | 数值 |",
        f"|------|------|",
        f"| 市场情绪 | {sentiment_label}（{sentiment_score:.2f}）|",
        f"| 北向资金净流入 | ¥{nb_net/1e8:.1f}亿 |",
        f"| 涨跌比 | {ad_ratio:.1%} |",
        "",
    ]

    if market_overview:
        lines += [market_overview, ""]

    lines += ["---", ""]

    # 买入推荐
    if buyable:
        lines += [
            "## 推荐买入",
            "",
            "| 股票 | 代码 | 评分 | 现价 | 建议仓位 | 建议金额 | 建议股数 |",
            "|------|------|------|------|---------|---------|---------|",
        ]
        for r in buyable:
            lines.append(
                f"| {r.name} | {r.code} | **{r.score:.1f}** | "
                f"¥{r.current_price:.2f} | {r.suggested_position_pct:.0%} | "
                f"¥{r.suggested_amount:,.0f} | {r.suggested_shares}股 |"
            )
        lines.append("")

        # 个股详细分析
        lines += ["### 个股分析", ""]
        for r in buyable:
            lines += [
                f"#### {r.name}（{r.code}）  评分 {r.score:.1f}",
                "",
            ]
            if r.code in stock_analyses:
                lines += [stock_analyses[r.code], ""]
            else:
                lines += [StockAnalyst._fallback_analysis(r), ""]

            # 关键指标小表
            feat = r.features
            feat_lines = []
            if "rsi" in feat:
                feat_lines.append(f"RSI={feat['rsi']:.1f}")
            if "ma_bull_count" in feat:
                feat_lines.append(f"MA多头={feat['ma_bull_count']}/3")
            if "macd_golden" in feat:
                feat_lines.append(f"MACD={'金叉' if feat['macd_golden'] else '未金叉'}")
            if "mom_20d" in feat and feat["mom_20d"] is not None:
                feat_lines.append(f"20日涨幅={feat['mom_20d']*100:.1f}%")
            if "pe_ttm" in feat and feat["pe_ttm"] is not None:
                feat_lines.append(f"PE={feat['pe_ttm']:.1f}")
            if feat_lines:
                lines += [f"`{'  |  '.join(feat_lines)}`", ""]

    else:
        lines += ["## 推荐买入", "", "> 今日无符合条件的买入标的。", ""]

    # 需关注但较贵的标的
    if warn:
        lines += [
            "---",
            "",
            "## 关注（资金不足，仅可买少量）",
            "",
            "| 股票 | 代码 | 评分 | 现价 | 1手金额 | 说明 |",
            "|------|------|------|------|--------|------|",
        ]
        for r in warn:
            lines.append(
                f"| {r.name} | {r.code} | {r.score:.1f} | "
                f"¥{r.current_price:.2f} | ¥{r.min_buy_amount:,.0f} | {r.warning_msg} |"
            )
        lines.append("")

    # 过滤掉的高价股（仅展示前几个，供参考）
    if skipped_expensive:
        lines += [
            "---",
            "",
            "## 已过滤（单手超过总资金）",
            "",
        ]
        for r in skipped_expensive:
            lines.append(f"- **{r.name}**（{r.code}）现价 ¥{r.current_price:.2f}，买1手需 ¥{r.min_buy_amount:,.0f}")
        lines.append("")

    # 风险提示
    lines += [
        "---",
        "",
        "## 风险提示",
        "",
        risk_summary if risk_summary else "请严格执行止损纪律（-8%），控制单股仓位不超过15%。",
        "",
        "---",
        "",
        "> **免责声明：** 本报告由程序自动生成，仅供参考，不构成投资建议。A股市场存在较大不确定性，请结合自身风险承受能力谨慎决策。",
    ]

    return lines
