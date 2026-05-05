# 策略优化建议与优先级

## 问题诊断

**核心问题**: 策略过度依赖上涨趋势，缺乏市场环境适应性
- 2023年 (震荡/下跌): -7.10%
- 2024年 (震荡): +7.90%, 回撤-24.76%
- 2025年 (上涨): +31.61%

---

## P0 - 紧急优化 (本周完成)

### 1. 增强止损机制 ⭐⭐⭐⭐⭐
**问题**: 2024年最大回撤-24.76%，风险失控

**方案**:
```python
# config/config.yaml
capital:
  stop_loss_pct: 0.08        # 单股止损 15% → 8%
  take_profit_pct: 0.15      # 止盈 20% → 15%
  max_position_pct: 0.15     # 单股上限 20% → 15%

  # 新增: 账户级止损
  account_stop_loss: 0.15    # 账户总亏损15%暂停交易
  account_drawdown_alert: 0.10  # 回撤10%发出警告
```

**预期**: 将最大回撤控制在-15%以内

---

### 2. 降低仓位配置 ⭐⭐⭐⭐⭐
**问题**: 满仓操作在震荡市风险过高

**方案**:
```python
# portfolio/manager.py
class PortfolioManager:
    def __init__(self, capital, max_utilization=0.70):  # 新增参数
        self.max_utilization = max_utilization  # 最多使用70%资金

    def evaluate(self, signals):
        available = self.capital * self.max_utilization  # 限制可用资金
        # ... 原有逻辑
```

**预期**: 保留30%现金应对回撤

---

### 3. 数据更新自动化 ⭐⭐⭐⭐
**问题**: 手动更新数据容易遗漏

**方案**:
```bash
# 立即执行
cd /Users/hailun/_code/stocks
bash scheduler_update.sh install
```

**验证**:
```bash
bash scheduler_update.sh status
```

---

## P1 - 高优先级 (2周内完成)

### 4. 市场环境判断 ⭐⭐⭐⭐⭐
**问题**: 策略不区分牛市/熊市/震荡市

**方案**: 新增市场状态模块
```python
# features/market_regime.py
"""市场环境判断"""
import pandas as pd
import numpy as np

class MarketRegime:
    def detect(self, index_code="000300"):  # 沪深300
        """判断市场状态"""
        df = self.cache.load_daily(index_code)
        if df is None or len(df) < 120:
            return "unknown"

        close = df['close']
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        ma120 = close.rolling(120).mean()

        latest = close.iloc[-1]

        # 牛市: 价格 > MA20 > MA60 > MA120
        if latest > ma20.iloc[-1] > ma60.iloc[-1] > ma120.iloc[-1]:
            return "bull"

        # 熊市: 价格 < MA20 < MA60 < MA120
        if latest < ma20.iloc[-1] < ma60.iloc[-1] < ma120.iloc[-1]:
            return "bear"

        return "sideways"
```

**集成到主流程**:
```python
# main.py
regime = MarketRegime().detect()

if regime == "bear":
    print("⚠️ 熊市环境，建议空仓观望")
    exit(0)
elif regime == "sideways":
    print("⚠️ 震荡市，降低仓位至50%")
    config["portfolio"]["max_utilization"] = 0.50
```

**预期**: 避免在不利环境交易

---

### 5. 动态权重调整 ⭐⭐⭐⭐
**问题**: 固定权重无法适应市场变化

**方案**:
```python
# scoring/factory.py
def get_dynamic_weights(regime):
    """根据市场环境动态调整权重"""
    weights = {
        "bull": {"rule": 0.45, "lgbm": 0.55},      # 牛市: 提高规则权重
        "sideways": {"rule": 0.30, "lgbm": 0.70},  # 震荡: 提高模型权重
        "bear": {"rule": 0.20, "lgbm": 0.80},      # 熊市: 保守
        "unknown": {"rule": 0.35, "lgbm": 0.65}    # 默认
    }
    return weights.get(regime, weights["unknown"])

# 使用
regime = MarketRegime().detect()
weights = get_dynamic_weights(regime)
config["scoring"]["ensemble_weights"] = weights
```

**预期**: 不同环境使用最优权重

---

### 6. 优化选股过滤 ⭐⭐⭐⭐
**问题**: 震荡市选出的股票质量不高

**方案**:
```python
# data/universe.py - 增加震荡市过滤
def layer_3_trend_filter(self, df, regime="unknown"):
    # 原有逻辑...

    if regime == "sideways":
        # 震荡市: 更严格的过滤
        df = df[df['volatility_20d'] < 0.03]  # 低波动
        df = df[df['volume_ratio'] > 1.2]     # 放量

    return df
```

**预期**: 提高震荡市选股质量

---

## P2 - 中优先级 (1个月内完成)

### 7. 补充基本面数据 ⭐⭐⭐
**问题**: baostock基本面字段不全(缺PE/PB/增速)

**方案**: 整合tushare或东方财富数据
```python
# fetch_fundamental_enhanced.py
"""整合多数据源获取完整基本面"""
import tushare as ts

def fetch_pe_pb_from_tushare(codes):
    """从tushare获取PE/PB"""
    pro = ts.pro_api(token)
    df = pro.daily_basic(trade_date='20250101',
                         fields='ts_code,pe_ttm,pb')
    return df
```

**预期**: PEG等指标更准确

---

### 8. 增加防守型指标 ⭐⭐⭐
**问题**: 缺少下跌保护

**方案**: 新增防守特征
```python
# features/defensive.py
"""防守型特征"""

def compute_defensive_features(df):
    close = df['close']
    high = df['high']
    low = df['low']

    features = {}

    # 下跌加速度
    returns = close.pct_change()
    features['downside_acceleration'] = returns.rolling(5).apply(
        lambda x: (x < 0).sum() / len(x)
    ).iloc[-1]

    # 支撑位距离
    support_20d = low.rolling(20).min()
    features['support_distance'] = (close.iloc[-1] - support_20d.iloc[-1]) / close.iloc[-1]

    # 波动率突增
    vol_20d = returns.rolling(20).std()
    vol_5d = returns.rolling(5).std()
    features['volatility_spike'] = vol_5d.iloc[-1] / vol_20d.iloc[-1] if vol_20d.iloc[-1] > 0 else 1

    return features
```

**预期**: 提前识别风险

---

### 9. 回测框架增强 ⭐⭐⭐
**问题**: 回测缺少分年度、分市场环境分析

**方案**:
```python
# backtest/analyzer.py
"""回测分析增强"""

def analyze_by_regime(trades, daily_values):
    """按市场环境分析"""
    regimes = []
    for date in daily_values.index:
        regime = MarketRegime().detect_at_date(date)
        regimes.append(regime)

    results = {}
    for regime in ['bull', 'bear', 'sideways']:
        mask = [r == regime for r in regimes]
        regime_values = daily_values[mask]
        results[regime] = {
            'return': (regime_values.iloc[-1] / regime_values.iloc[0] - 1),
            'sharpe': calculate_sharpe(regime_values),
            'max_dd': calculate_max_drawdown(regime_values)
        }

    return results
```

**预期**: 了解策略在不同环境的表现

---

## P3 - 低优先级 (2-3个月完成)

### 10. 多策略组合 ⭐⭐⭐
**方案**: 开发均值回归策略作为补充
- 趋势策略: 牛市使用
- 均值回归: 震荡市使用
- 防守策略: 熊市使用

### 11. 机器学习优化 ⭐⭐
**方案**:
- 使用XGBoost/CatBoost替代LightGBM
- 增加时序特征(LSTM)
- 特征重要性分析

### 12. 实盘监控系统 ⭐⭐
**方案**:
- 实时监控持仓
- 自动风险预警
- 交易日志分析

---

## 实施路线图

### Week 1-2 (P0)
- [ ] Day 1-2: 实施止损优化
- [ ] Day 3-4: 降低仓位配置
- [ ] Day 5: 安装数据更新定时任务
- [ ] Day 6-7: 回测验证P0优化效果

### Week 3-4 (P1)
- [ ] Day 8-10: 开发市场环境判断模块
- [ ] Day 11-12: 实现动态权重调整
- [ ] Day 13-14: 优化选股过滤逻辑
- [ ] Day 15: 回测验证P1优化效果

### Month 2 (P2)
- [ ] Week 5-6: 补充基本面数据
- [ ] Week 7: 增加防守型指标
- [ ] Week 8: 回测框架增强

### Month 3+ (P3)
- [ ] 多策略组合开发
- [ ] 机器学习优化
- [ ] 实盘监控系统

---

## 预期效果

### 优化前 (当前)
- 2023: -7.10%
- 2024: +7.90% (回撤-24.76%)
- 2025: +31.61%

### 优化后 (预期)
- 2023: -3% ~ 0% (减少亏损)
- 2024: +10% ~ +15% (回撤<-15%)
- 2025: +25% ~ +30% (略降但更稳定)
- **三年Sharpe > 1.0**

---

## 快速启动

```bash
# 1. 立即执行P0优化
cd /Users/hailun/_code/stocks

# 安装定时任务
bash scheduler_update.sh install

# 2. 修改配置
# 编辑 config/config.yaml，调整止损和仓位参数

# 3. 回测验证
uv run python backtest.py --start 2023-01-01 --end 2025-12-31

# 4. 对比优化前后效果
```
