# AGENTS.md — A股智能投资助手

> 本文档供 AI 助手快速理解本项目架构、数据流和开发规范。项目面向 A 股量化投资，核心能力是：每日从 5000+ 股票中筛选 10–20 只高潜力标的并生成可执行日报，同时提供完整的回测验证体系。

---

## 1. 项目概览

| 项 | 内容 |
|---|---|
| **语言/环境** | Python 3.13+，使用 `uv` 管理依赖，虚拟环境为 `.venv/` |
| **数据科学** | pandas, numpy, scikit-learn, pyarrow |
| **技术指标** | pandas-ta（支持回退到纯 pandas 实现） |
| **机器学习** | XGBoost, LightGBM |
| **数据源** | akshare（主力）, baostock, efinance（东方财富）, Tushare Pro（可选） |
| **LLM 集成** | Anthropic SDK（Claude）, OpenAI-compatible API（Kimi/GLM/DeepSeek） |
| **数据存储** | SQLite（元数据/基本面/市场情绪）+ Parquet（每只股票独立日线文件，列式压缩） |
| **配置管理** | YAML（`config/config.yaml`）+ python-dotenv（`.env` 存 API keys） |
| **报告生成** | Jinja2 模板 + Markdown 输出到 `reports/daily/` 和 `reports/backtest/` |

---

## 2. 目录结构与核心文件

```
├── config/              # 全局配置（config.yaml + __init__.py 加载器）
├── data/                # 数据层：抓取、缓存、股票池管理
│   ├── fetcher.py       # akshare 增量数据抓取（行情/基本面/市场情绪）
│   ├── multi_source.py  # 多数据源管理（efinance/Tushare）
│   ├── cache.py         # CacheManager：SQLite + Parquet 双层存储
│   └── universe.py      # UniverseManager：三层过滤将 5000+ 股票缩减到 ~500
├── features/            # 特征工程
│   ├── pipeline.py      # 核心入口 build_feature_matrix()
│   ├── technical.py     # 30+ 技术指标（MA/RSI/MACD/布林带/动量/量价...）
│   ├── fundamental.py   # 基本面特征（PE/PB/ROE/PEG/行业分位数）
│   ├── market.py        # 市场情绪（北向/涨跌比/融资余额）
│   ├── enhanced.py      # 增强特征（多周期动量/加速度/波动率比率）
│   ├── feature_store.py # 列式特征仓库（每特征独立 Parquet）
│   └── dynamic_weights.py # 市场环境动态权重（牛/震荡/熊）
├── scoring/             # 评分层
│   ├── base.py          # BaseScorer（ABC）+ EnsembleScorer
│   ├── rule_based.py    # RuleBasedScorer：5 维度规则评分
│   ├── lgbm_scorer.py   # LGBMScorer（23 特征，概率→[-10,10]）
│   ├── xgb_scorer.py    # XGBoostScorer（35 特征，含增强特征）
│   └── __init__.py      # create_scorer() 工厂
├── portfolio/           # 资金与风控
│   ├── capital.py       # CapitalManager：分数档位制仓位 + 可买性判断
│   └── risk.py          # RiskManager：硬止损/止盈/跟踪止损/评分减仓
├── backtest/            # 回测引擎
│   ├── engine.py        # BacktestEngine：逐日 point-in-time 回放
│   ├── simulator.py     # TradeSimulator：滑点/手续费/印花税
│   └── metrics.py       # 绩效指标（Sharpe/Calmar/Alpha/Beta/信息比率）
├── llm/                 # LLM 抽象层
│   ├── base.py          # BaseLLM（ABC）
│   ├── factory.py       # LLMFactory：延迟加载 + 单例
│   └── analyst.py       # StockAnalyst：封装所有 prompt（个股/市场/风险）
├── report/              # 报告生成
│   ├── daily.py         # generate_daily_report()：Markdown 日报
│   └── backtest_report.py # generate_backtest_report()：回测报告
├── main.py              # 实盘日报主入口
├── backtest.py          # 回测 CLI 入口
├── train.py             # 模型训练脚本
└── docs/                # 16 个 md 文档（设计/优化/使用指南等）
```

---

## 3. 核心数据流

### 3.1 实盘日报流程（`main.py`）

```
0. 市场环境检测 (MarketRegime.detect) → bull/sideways/bear/unknown
   ├─> bear（熊市）→ 空仓观望，直接 return，不生成本日推荐
   ├─> 动态调整 ensemble 权重（get_dynamic_weights 覆盖 config）
   └─> sideways（震荡市）→ max_utilization 降至 50%

1. 可选：更新数据 (DataFetcher，--update-data)
   └─> 股票列表 / 基本面 / 市场情绪 / 增量日线（每次最多 200 支）

2. 获取股票池 (UniverseManager.get_universe)
   └─> Layer1 硬过滤（排除ST/退市/B股/上市<1年）
   └─> Layer2 基本面初筛（PE/市值）
   └─> Layer3 技术趋势初筛（MA20 > MA60 比例 > 20%）
   └─> ~500 只候选

3. 计算特征 (build_feature_matrix)
   ├─> technical.compute()   → 个股技术特征
   ├─> fundamental.compute() → 个股基本面特征
   └─> market.compute()      → 截面市场情绪特征

4. 评分 (create_scorer → scorer.score)
   └─> RuleBased / LGBM / Ensemble → [-10, 10] 分数
   └─> 加市场情绪调整：scores = (scores + sentiment_adj × 0.3).clip(-10, 10)
   └─> LGBM/Ensemble 模型未就绪时自动 fallback 到 RuleBasedScorer

5. 获取现价 → 从 cache 加载当日收盘价

6. 资金评估 (CapitalManager.batch_evaluate)
   └─> 按评分档位确定仓位 → 检查买得起/超预算/跳过

7. 生成报告 (generate_daily_report)
   ├─> 可选：LLM 生成市场概览 + 个股分析 + 风险提示
   ├─> LLM 失败时 catch Exception，fallback 到规则生成
   └─> 输出 Markdown 到 reports/daily/YYYY-MM-DD.md
```

### 3.2 回测流程（`backtest.py → BacktestEngine.run`）

```
逐交易日回放：
for each trade_date:
  1. get_universe(as_of_date=trade_date)      ← 只用截止该日数据
  2. build_feature_matrix(as_of_date=trade_date) ← point-in-time
  3. scorer.score() + 市场情绪调整
  4. 持仓风控检查：
     - 硬止损 -8%
     - 固定止盈 +20%（代码硬编码，覆盖 config 的 +15%）
     - 跟踪止损（浮盈>5%后从最高价回撤>12%触发）
     - 评分减仓（连续3日<-2才减仓；<-6.0 直接触发无需确认）
     - 减仓冷却期 5 个交易日
     - 最小持仓期 14 天（期间不触发评分减仓）
     - 减仓时：持仓≤100股改为 sell，否则减半（取整到100股倍数）
     - 交易金额 < 500 元跳过
  5. 买入信号生成：
     - slots_needed = max(0, target_positions - 当前持仓数)
     - 可用资金 = cash - total × 10%（最少保留 10% 现金）
     - per_slot_budget = 可用资金 / slots_needed
     - 候选池 = 评分 top 40 只（top_n × 2）
     - 成交价 = 当日收盘价 × (1 ± 0.002) 滑点
       ⚠️ 注意：代码实际使用当日收盘价，非次日开盘价
  6. 记录当日组合价值（持仓按当日收盘价估值）

最后：calc_metrics() 计算绩效指标
```

---

## 4. 关键类与函数速查

| 类/函数 | 位置 | 作用 |
|---------|------|------|
| `get_config()` | `config/__init__.py` | 全局 YAML 配置单例 |
| `CacheManager` | `data/cache.py` | SQLite + Parquet 数据缓存 |
| `DataFetcher` | `data/fetcher.py` | akshare 数据抓取（增量更新） |
| `UniverseManager.get_universe()` | `data/universe.py` | 三层过滤生成候选股票池 |
| `build_feature_matrix()` | `features/pipeline.py` | 特征流水线主入口 |
| `TechnicalFeatures.compute()` | `features/technical.py` | 单股技术特征计算 |
| `RuleBasedScorer.score()` | `scoring/rule_based.py` | 规则评分（5维度加权） |
| `LGBMScorer / XGBoostScorer` | `scoring/lgbm_scorer.py` / `xgb_scorer.py` | ML 模型评分器 |
| `EnsembleScorer` | `scoring/base.py` | 多模型加权集成 |
| `create_scorer()` | `scoring/__init__.py` | 评分器工厂 |
| `CapitalManager.evaluate()` | `portfolio/capital.py` | 单股资金可买性+仓位评估 |
| `RiskManager.check_position()` | `portfolio/risk.py` | 持仓止损/止盈/减仓判断 |
| `BacktestEngine.run()` | `backtest/engine.py` | 回测主循环 |
| `TradeSimulator` | `backtest/simulator.py` | 滑点/手续费/印花税模拟 |
| `calc_metrics()` | `backtest/metrics.py` | 回测绩效指标计算 |
| `StockAnalyst` | `llm/analyst.py` | LLM 股票分析封装 |
| `LLMFactory.create()` | `llm/factory.py` | LLM provider 工厂 |
| `generate_daily_report()` | `report/daily.py` | Markdown 日报生成 |
| `main.py::run()` | `main.py` | 实盘日报完整流程 |
| `backtest.py::main()` | `backtest.py` | 回测 CLI 入口 |

---

## 5. 配置要点（`config/config.yaml`）

- **`portfolio`**：目标持仓 8 只，最大 12 只，最少保留 10% 现金
- **`capital`**：总资金 20 万，单股最大 15%，资金使用率 70%，最小下单 500 元
  - 仓位档位：high(≥7分→15%) / medium(≥4分→8%) / low(≥2分→4%)
  - 止盈线从 `config.yaml` 的 `capital.take_profit_pct` 读取（默认 +15%）
- **`llm`**：默认 kimi（moonshot-v1-8k），provider 可切换 claude/kimi/glm/deepseek，API key 从 `.env` 读取
- **`universe`**：上市≥365天，10日均成交额≥5000万，市值≥20亿，PE≤100（pe_ttm≤0 保留），排除ST/退市/B股
  - 北交所已过滤（code.startswith("4") / "8")）
- **`technical`**：MA(5/20/60/120)、RSI(14, 30/70)、MACD(12/26/9)、布林带(20, 2)、成交量MA(20)
- **`scoring`**：mode = ensemble（rule×0.35 + lgbm×0.65），top_n=20，min_score_to_show=1.0
  - LGBM/Ensemble 模型未就绪时自动 fallback 到 RuleBased
- **`backtest`**：手续费万三（双边），印花税千一（卖出），滑点千二，基准沪深300(sh000300)

---

## 6. 开发规范与重要约束

1. **三层过滤是性能核心**：`UniverseManager` 将 5000+ 股票缩减到 ~500 只，避免全市场计算复杂特征。修改过滤条件会显著影响运行时间和候选质量。

2. **评分器插件化**：`BaseScorer` 抽象基类确保 Rule/LGBM/XGBoost/Ensemble 可互换。新增评分器需继承 `BaseScorer`，实现 `score(features) -> pd.Series`（值域 `[-10, 10]`）。

3. **Point-in-Time 防泄漏**：回测严禁使用未来数据。`BacktestEngine` 每个交易日只使用 `as_of_date` 之前的数据。
   - 回测买入/卖出成交优先使用次日开盘价（`_get_next_open_price`），获取不到时回退到当日收盘价。

4. **双层数据存储**：SQLite 适合结构化查询（股票列表、基本面、市场情绪），Parquet 适合时序数据（每只股票的日线独立文件，列式压缩读取极快）。新增数据类型需先判断存 SQLite 还是 Parquet。

5. **风控体系多层**：
   - 个股硬止损 -8%、固定止盈从 config 读取（默认 +15%）
   - 跟踪止损（浮盈≥5%后从最高价回撤>12%触发）
   - 评分减仓：连续 **3 日**评分<-2.0 触发；**<-6.0 直接触发无需确认**
   - 减仓冷却期 **5 个交易日**；减仓时持仓≤100股则直接 sell，否则减半
   - 最小持仓期 **14 自然日**（期间不触发评分减仓）
   - 账户级止损 -15%、账户回撤预警 -10%
   - 单股仓位上限 15%、现金保留 10%、最小下单 500 元

6. **XGBoost 过拟合警示**：XGBoost 在 2025 年牛市回测收益高达 94.98%，但 2023–2025 完整周期年化仅 9.98% 且最大回撤 -30.79%。项目默认使用 Ensemble（Rule×0.35 + LightGBM×0.65）以平衡收益与风险。

7. **LLM 是可选增强层**：核心信号完全由量化评分和风控规则产生。`--no-llm` 可跳过所有 LLM 调用。LLM 失败时有规则备用分析（`_fallback_analysis`）。

8. **无单元测试，回测即验证**：项目没有 pytest 测试套件。所有策略调优和验证都通过 `backtest.py` 在历史数据上完成。修改评分/特征/风控逻辑后，**必须运行回测验证**。

---

## 8. 已知问题与陷阱（代码 vs 配置不一致）

### 未修复

| 问题 | 位置 | 详情 | 影响 |
|------|------|------|------|
| **模型 fallback** | `scoring/__init__.py` | ensemble/lgbm 模式下若模型未加载成功，自动回退到 RuleBased | 运行时不报错但策略降级 |

### 已修复 ✅

| 问题 | 位置 | 修复方式 |
|------|------|----------|
| **止盈线硬编码** | `portfolio/risk.py` | `TAKE_PROFIT_PCT` 改为从 `config.yaml` 的 `capital.take_profit_pct` 读取 |
| **成交价格非次日开盘** | `backtest/engine.py` | 新增 `_get_next_open_price()`，买入/卖出成交时优先使用次日开盘价；获取不到时回退到当日收盘价 |
| **北交所未过滤** | `data/universe.py` | 恢复北交所过滤（`code.startswith("4")` / `"8")`）|

---

## 9. 常用 CLI 命令

```bash
# 运行实盘日报（生成今日推荐）
python main.py

# 跳过 LLM，仅生成量化部分
python main.py --no-llm

# 运行回测
python backtest.py --start 2023-01-01 --end 2025-12-31

# 训练模型
python train.py
python train_xgboost.py

# 数据初始化与更新
python init_data.py
python fetch_baostock.py

# 权重优化
python optimize_weights.py

# 检查数据完整性
python check_data_integrity.py
python monitor_data_quality.py
```

---

## 10. 扩展指南

- **新增数据源**：在 `data/multi_source.py` 中添加 provider，遵循统一接口返回 `pd.DataFrame`。
- **新增特征**：在 `features/` 下新建模块或扩充现有模块，在 `pipeline.py` 的 `build_feature_matrix()` 中合并。
- **新增评分器**：继承 `scoring/base.py` 中的 `BaseScorer`，在 `scoring/__init__.py` 的 `create_scorer()` 中注册。
- **修改风控规则**：编辑 `portfolio/risk.py`，注意最小持仓期和连续评分减仓的联动逻辑。
- **修改报告模板**：编辑 `report/templates/` 下的 Jinja2 模板，或修改 `report/daily.py` / `backtest_report.py` 的渲染逻辑。
