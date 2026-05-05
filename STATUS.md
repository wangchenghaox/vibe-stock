# 项目状态

## ✅ 已完成 (2026-03-08)

### 模型优化
- XGBoost模型训练完成（35个特征，AUC 0.734）
- 特征缓存系统（111万样本，秒级加载）
- 增强特征：ATR、相对强度、PEG、多周期动量等

### 数据源增强
- efinance集成（东方财富数据）
- 多数据源管理器（支持efinance + Tushare Pro）
- 龙虎榜特征框架（暂时禁用，API调用慢）

### 策略优化
- 止损优化：-8%个股，-15%账户
- 仓位控制：70%资金使用率
- 市场环境检测：牛/熊/震荡识别
- 动态权重调整

## 📊 回测结果对比

### 2025年（牛市）
| 策略 | 收益率 | 最大回撤 | Sharpe |
|------|--------|----------|--------|
| 优化前 | 15.87% | -8.02% | 1.190 |
| 优化后 | 6.54% | -19.74% | 0.310 |
| XGBoost | **94.98%** | -10.83% | **3.374** |

### 2023-2025（完整周期）
| 策略 | 年化收益 | 最大回撤 | Sharpe |
|------|----------|----------|--------|
| 优化后 | 6.85% | **-19.74%** | 0.310 |
| XGBoost | 9.98% | -30.79% | 0.470 |

## 🎯 关键发现

1. **XGBoost在牛市表现惊人**（94.98%），但熊市/震荡市表现不佳
2. **优化后策略回撤控制更好**（-19.74% vs -30.79%）
3. **模型过度拟合牛市特征**，不建议单独使用XGBoost

## 📝 当前配置

### 评分器
- 模式：Ensemble（Rule×0.35 + LightGBM×0.65）
- XGBoost模型：`scoring/models/xgb_enhanced.json`（35特征）
- LightGBM模型：`scoring/models/lgbm_baostock.txt`（23特征）

### 风控参数
```yaml
capital:
  total: 200000
  max_position_pct: 0.15      # 单股最多15%
  max_utilization: 0.70        # 使用70%资金
  stop_loss_pct: -0.08         # 个股止损-8%
  take_profit_pct: 0.15        # 止盈15%
  account_stop_loss: -0.15     # 账户止损-15%
```

### 数据源
- 主力：baostock（日线数据）
- 补充：efinance（已集成，龙虎榜暂时禁用）
- 可选：Tushare Pro（需配置token）

## 🚀 快速启动

```bash
# 生成今日报告
uv run python main.py

# 回测验证
uv run python backtest.py --start 2025-01-01 --end 2025-12-31

# 训练模型（使用缓存）
uv run python train_xgboost.py --use-cache --output scoring/models/xgb_v2.json

# 定时任务
bash scheduler_update.sh install
```

## ⚠️ 已知问题

1. 基本面数据缺失（akshare接口问题）
2. 龙虎榜API调用慢（已禁用）
3. XGBoost模型过拟合牛市

## 🔄 下一步优化建议

### 高优先级
1. 修复基本面数据缺失
2. 行业分散约束（单行业≤40%）
3. 三模型Ensemble（Rule+LightGBM+XGBoost）

### 中优先级
4. 动态仓位管理（牛市80%，震荡60%，熊市30%）
5. 交易成本优化（减少换手）
6. 特征IC分析

### 低优先级
7. 在线学习机制
8. 因子轮动
9. 深度学习模型
