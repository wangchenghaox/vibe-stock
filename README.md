# A股智能投资助手

基于机器学习的A股量化投资系统，每日自动筛选优质标的并生成投资报告。

## 核心特性

- 🤖 **机器学习驱动**：XGBoost + LightGBM双模型，35+技术与基本面特征
- 📊 **多层筛选**：从5000+股票中精选10-20只高潜力标的
- 🛡️ **风险控制**：个股止损-8%，账户止损-15%，最大回撤控制在20%以内
- 📈 **回测验证**：2025年收益94.98%（XGBoost），Sharpe 3.374
- 🔄 **自动化**：定时任务每日17:30自动更新数据并生成报告

## 快速开始

### 1. 环境配置

```bash
# 安装依赖
uv sync

# 配置API密钥
cp .env.example .env
# 编辑 .env，填入 Tushare token（可选）
```

### 2. 初始化数据

```bash
# 快速初始化（CSI300样本，约10分钟）
uv run python init_data.py --codes top100

# 完整市场（5000+股票，约1-2小时）
uv run python init_data.py --codes all
```

### 3. 生成报告

```bash
# 生成今日投资报告
uv run python main.py

# 指定日期
uv run python main.py --date 2026-02-28

# 先更新数据再生成报告
uv run python main.py --update-data
```

报告保存在 `reports/daily/` 目录。

## 回测验证

```bash
# 回测2025年
uv run python backtest.py --start 2025-01-01 --end 2025-12-31

# 回测2023-2025完整周期
uv run python backtest.py --start 2023-01-01 --end 2025-12-31

# 自定义初始资金
uv run python backtest.py --start 2025-01-01 --end 2025-12-31 --capital 300000
```

## 模型训练

```bash
# 训练XGBoost模型
uv run python train_xgboost.py --start 2023-01-01 --end 2025-12-31 --forward-days 10

# 使用特征缓存加速（第二次训练）
uv run python train_xgboost.py --use-cache

# 训练LightGBM模型
uv run python train.py --start 2023-01-01 --end 2025-12-31
```

## 自动化部署

```bash
# 安装定时任务（每日17:30执行）
bash scheduler_update.sh install

# 查看运行状态
bash scheduler_update.sh status

# 手动执行一次
bash scheduler_update.sh run

# 卸载定时任务
bash scheduler_update.sh uninstall
```

## 项目结构

```
├── data/              # 数据层
│   ├── cache.py       # 数据缓存管理
│   ├── fetcher.py     # 数据获取（baostock）
│   ├── universe.py    # 股票池筛选
│   └── multi_source.py # 多数据源管理
├── features/          # 特征工程
│   ├── technical.py   # 技术指标
│   ├── fundamental.py # 基本面指标
│   ├── enhanced.py    # 增强特征
│   └── pipeline.py    # 特征流水线
├── scoring/           # 评分层
│   ├── rule_based.py  # 规则评分器
│   ├── lgbm_scorer.py # LightGBM评分器
│   ├── xgb_scorer.py  # XGBoost评分器
│   └── models/        # 训练好的模型
├── portfolio/         # 资金管理
│   ├── capital.py     # 仓位管理
│   └── risk.py        # 风险控制
├── backtest/          # 回测引擎
│   └── engine.py      # 回测核心逻辑
├── config/            # 配置文件
│   └── config.yaml    # 全局配置
└── reports/           # 报告输出
    ├── daily/         # 日报
    └── backtest/      # 回测报告
```

## 配置说明

编辑 `config/config.yaml` 调整策略参数：

```yaml
capital:
  total: 200000              # 总资金
  max_position_pct: 0.15     # 单股最多15%
  max_utilization: 0.70      # 使用70%资金
  stop_loss_pct: -0.08       # 个股止损-8%
  take_profit_pct: 0.15      # 止盈15%
  account_stop_loss: -0.15   # 账户止损-15%

scoring:
  mode: ensemble             # rule | lgbm | xgb | ensemble
  ensemble_weights:
    rule: 0.35
    lgbm: 0.65
  top_n: 20                  # 展示前20只
  min_score_to_show: 0       # 最低评分阈值
```

## 性能表现

### 2025年回测（牛市）
- XGBoost：收益94.98%，回撤-10.83%，Sharpe 3.374
- 优化策略：收益6.54%，回撤-19.74%，Sharpe 0.310

### 2023-2025完整周期
- XGBoost：年化9.98%，回撤-30.79%，Sharpe 0.470
- 优化策略：年化6.85%，回撤-19.74%，Sharpe 0.310

**结论**：XGBoost在牛市表现惊人，但熊市/震荡市表现不佳。建议使用Ensemble模式平衡收益与风险。

## 数据源

- **主力**：baostock（免费，稳定，无限制）
- **补充**：efinance（东方财富，龙虎榜数据）
- **可选**：Tushare Pro（需注册token，财务数据更全）

详见 `docs/data_sources.md`

## 文档

- `STATUS.md` - 项目当前状态
- `docs/design.md` - 系统设计文档
- `docs/optimization_results_2024.md` - 优化效果对比
- `docs/data_sources.md` - 数据源说明

## 许可证

MIT License
