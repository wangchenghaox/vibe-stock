# Ensemble 权重优化与 QualityScorer 引入结果

## 测试日期
2026-05-04

## 背景

原有 RuleBased + LGBM 两个评分器在所有权重组合下回测结果完全一致（23.16%），原因是两者都 heavily 依赖 technical 特征，排名相关性极高。为此引入第三个独立评分器 QualityScorer（深度基本面），试图产生互补效应。

## 新基准（QualityScorer 未激活时）

| 指标 | 数值 |
|------|------|
| 总收益率 | **26.95%** |
| 年化收益 | 9.15% |
| 最大回撤 | -7.11% |
| Sharpe | **0.786** |

> 注：此结果高于此前记录的 23.16%，主要受益于近期修复（model loading bug、point-in-time 数据、universe 过滤优化等）。

## QualityScorer 设计

**差异化逻辑**：完全聚焦基本面质量（ROE、盈利、估值、规模），与技术面评分器形成互补。

**评分维度**：
1. profitability（weight 0.45）：roe_score + growth_score
2. valuation（weight 0.40）：pe_score + pb_score + peg_score
3. quality_scale（weight 0.15）：市值中性（100-500亿最优，偏离扣分）

**配置驱动**：`config.yaml` 中 `scoring.quality_dimensions` 可动态调整。

## 权重组合测试结果

| rule | lgbm | quality | 总收益 | 年化 | 最大回撤 | Sharpe | 说明 |
|------|------|---------|--------|------|----------|--------|------|
| 0.35 | 0.65 | 0.00 | **26.95%** | 9.15% | -7.11% | **0.786** | 新基准 |
| 0.35 | 0.60 | 0.05 | 12.52% | 4.42% | -7.31% | 0.312 | quality 拉低收益 |
| 0.30 | 0.50 | 0.20 | 8.24% | 2.95% | -6.61% | 0.193 | quality 权重过高 |
| 0.25 | 0.55 | 0.20 | 1.04% | 0.38% | -7.46% | -0.180 | buggy 版本 |

## 关键发现

1. **QualityScorer 信号与现有评分器方向相反**：在 A 股 2023-2025 牛市中，"基本面好"≠"会涨"。质量因子（高 ROE、低估值、大市值）与动量/趋势因子负相关。

2. **任何正 quality 权重都会拉低收益**：即使 quality 仅占 5%，总收益也从 26.95% 降至 12.52%。

3. **评分范围过窄**：QualityScorer 评分范围 [-2.40, 2.04]，远低于 RuleBased/LGBM 的 [-10, 10]，说明基本面特征在当前数据中的区分度有限。

4. **已修复的 bug**：
   - 初始版本 `pe_industry_rank` 因 `industry` 列缺失全部为 NaN
   - 初始版本 market_cap 评分逻辑错误，大市值股票全部被 clip 到满分 10

## 最终配置

QualityScorer 采用**条件激活**策略：

- **牛市/震荡市/未知**：`quality = 0`（不激活，避免拉低收益）
- **熊市**：`quality = 0.15`（质量股防御性更强，降低回撤）

```yaml
# config/config.yaml
scoring:
  ensemble_weights:
    rule: 0.35
    lgbm: 0.65
    quality: 0.00
```

```python
# features/dynamic_weights.py
weights = {
    "bull":     {"rule": 0.35, "lgbm": 0.65, "quality": 0.00},
    "sideways": {"rule": 0.35, "lgbm": 0.65, "quality": 0.00},
    "bear":     {"rule": 0.30, "lgbm": 0.55, "quality": 0.15},
    "unknown":  {"rule": 0.35, "lgbm": 0.65, "quality": 0.00},
}
```

## 代码变更

- `scoring/quality_scorer.py` — 新建，深度基本面评分器
- `scoring/__init__.py` — `create_scorer()` 支持三维 ensemble
- `config/config.yaml` — 新增 `quality_dimensions` 和 `ensemble_weights.quality`
- `features/dynamic_weights.py` — 支持三权重动态调整

## 后续建议

- **短期**：保持当前条件激活配置，继续监控 QualityScorer 在熊市中的表现
- **中期**：考虑训练一个基于基本面特征的 LightGBM 模型（与现有 technical LGBM 区分），可能产生更好的基本面信号
- **长期**：如果质量因子在 A 股长期无效，可将 QualityScorer 替换为 **DefensiveScorer**（基于波动率/ATR/下行风险），专注降低回撤
