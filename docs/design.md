# A股智能投资助手 — 系统设计文档 v2

> 最后更新：2026-03-01

---

## 一、项目目标

构建一套运行在本地 MacBook Air 上的 A 股投资辅助系统，每日定时执行，从全市场筛选标的，结合规则策略与轻量 ML 模型，输出可执行的交易建议（Markdown 日报）；同时提供历史回测能力，方便策略验证与迭代。

**核心约束：**
- 无 GPU，计算量需控制在 MacBook Air 可接受范围
- 不依赖实时行情订阅，使用每日收盘后的日线数据
- 所有数据本地存储，不依赖付费数据源

---

## 二、设计原则

| 原则 | 说明 |
|------|------|
| 分层过滤 | 全市场 5000+ 股逐层缩减，避免对全量数据做重计算 |
| 接口隔离 | 评分层、LLM 层均为抽象接口，便于替换升级 |
| 实盘/回测共用策略 | 策略逻辑只写一次，回测引擎通过时间注入复用 |
| 资金硬约束 | 买不起的标的在输出前过滤，不进入推荐列表 |
| 可观测 | 每步中间结果可落盘，便于排查和复盘 |

---

## 三、系统架构

```
┌──────────────────────────────────────────────────────────────┐
│                        入口层 Entry                           │
│   main.py daily      backtest.py --start --end    train.py  │
└────────────┬─────────────────┬───────────────────────────────┘
             │                 │
             ▼                 ▼
┌─────────────────────────────────────────────────────────────┐
│                    数据层 Data Layer                          │
│                                                             │
│  Universe Manager    →    Fetcher (akshare)                 │
│  全市场分层过滤               日线/财务/情绪数据               │
│                              ↓ 增量更新                      │
│                         SQLite + Parquet                    │
└──────────────────────────────┬──────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────┐
│                   特征层 Feature Engineering                  │
│  TechnicalFeatures    FundamentalFeatures    MarketFeatures  │
│  MA/MACD/RSI/布林带    PE/PB/ROE/增速         北向/情绪/板块  │
│              → 统一输出 DataFrame: stock × features          │
└──────────────────────────────┬──────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────┐
│                评分层 Scoring Layer  ★ 核心接口 ★             │
│                                                             │
│           BaseScorer (ABC)                                  │
│      score(features: DataFrame) → Series[code, float]       │
│               │                          │                  │
│      RuleBasedScorer              MLScorer (ABC)            │
│      (规则评分，无需训练)           ├── LGBMScorer  ← 当前   │
│                                   ├── SklearnScorer         │
│                                   └── [预留] NNScorer        │
│                    └──── EnsembleScorer ────┘               │
│                      (加权融合，权重可配置)                   │
└──────────────────────────────┬──────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────┐
│                  资金与风控层 Capital & Risk                   │
│  - 资金上限检查：price × 100手 > 单股预算 → 警告/过滤         │
│  - 停牌 / ST / 涨跌停检查 → 自动排除                         │
│  - 仓位建议：评分 → 分级仓位（轻/中/重）                      │
│  - 止损线配置                                               │
└──────────────┬───────────────────────────┬─────────────────┘
               ↓                           ↓
┌──────────────────────────┐  ┌──────────────────────────────┐
│   LLM 分析层 LLM Layer   │  │   回测引擎 Backtest Engine    │
│                          │  │                              │
│  BaseLLM (ABC)           │  │  时间回放 → 逐日执行策略      │
│  ├── ClaudeLLM           │  │  模拟成交 → 计算收益曲线      │
│  ├── KimiLLM             │  │  输出指标 + 回测 Markdown 报告│
│  ├── GLMLLM              │  └──────────────────────────────┘
│  ├── DeepSeekLLM         │
│  └── [预留] QwenLLM      │
│  LLMFactory (工厂类)      │
└──────────────┬───────────┘
               ↓
┌─────────────────────────────────────────────────────────────┐
│                   报告层 Report Layer                         │
│  每日 Markdown 日报：市场概览 + 推荐列表 + 风险提示           │
│  回测 Markdown 报告：收益曲线 + 交易明细 + 策略指标           │
└─────────────────────────────────────────────────────────────┘
```

---

## 四、全市场分层过滤

```
全市场 ~5000 股
    ↓ 第一层 硬过滤（毫秒级，无需历史数据）
      排除：ST/*ST、停牌、上市不足 180 天、日均成交额 < 3000 万
      → ~2500 股

    ↓ 第二层 基本面初筛
      排除：连续 2 年亏损、PE > 200（非负值）、总市值 < 5 亿
      → ~1200 股

    ↓ 第三层 技术趋势初筛
      排除：MA20 持续 60 日低于 MA120（长期下降趋势）
      → ~500 股 进入精细评分
```

---

## 五、评分层接口规范

```python
# scoring/base.py

from abc import ABC, abstractmethod
import pandas as pd

class BaseScorer(ABC):
    """
    评分器抽象接口。
    所有评分器必须实现 score 方法，输出标准化评分。
    """

    @abstractmethod
    def score(self, features: pd.DataFrame) -> pd.Series:
        """
        参数:
            features: DataFrame，index=stock_code，columns=特征列
        返回:
            Series，index=stock_code，value ∈ [-10, 10]
        """

    def name(self) -> str:
        return self.__class__.__name__


class EnsembleScorer(BaseScorer):
    """
    集成评分器：多个子评分器加权融合。
    scorers: [(scorer_instance, weight), ...]
    权重无需归一化，内部自动处理。
    """

    def __init__(self, scorers: list[tuple[BaseScorer, float]]):
        self.scorers = scorers

    def score(self, features: pd.DataFrame) -> pd.Series:
        total_weight = sum(w for _, w in self.scorers)
        result = None
        for scorer, weight in self.scorers:
            s = scorer.score(features) * (weight / total_weight)
            result = s if result is None else result.add(s, fill_value=0)
        return result.clip(-10, 10)
```

---

## 六、LLM 层接口规范

```python
# llm/base.py

from abc import ABC, abstractmethod

class BaseLLM(ABC):
    """
    LLM 抽象接口，所有 provider 实现此接口。
    """

    @abstractmethod
    def chat(self, messages: list[dict], **kwargs) -> str:
        """
        messages 格式遵循 OpenAI 标准:
        [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
        """

    @abstractmethod
    def name(self) -> str:
        """返回 provider 名称，如 'claude', 'kimi'"""
```

### 已支持的 Provider

| Provider | 模型 | API 兼容 | 说明 |
|----------|------|----------|------|
| Claude | claude-sonnet-4-6 | Anthropic SDK | 主力，报告润色质量最高 |
| Kimi | moonshot-v1-8k | OpenAI 兼容 | 中文理解强，长文本 |
| GLM | glm-4-flash | OpenAI 兼容 | 免费额度多，适合高频调用 |
| DeepSeek | deepseek-chat | OpenAI 兼容 | 推理能力强，成本低 |

工厂类通过 `config.yaml` 中的 `llm.provider` 字段决定使用哪个 provider。

---

## 七、回测引擎设计

### 运行方式
```bash
python backtest.py --start 2025-01-01 --end 2025-12-31 --capital 200000
```

### 核心逻辑
```
for each trading_day in [start, end]:
    1. 加载该日截面特征（仅使用 trading_day 之前的数据，防止未来数据泄漏）
    2. 执行分层过滤 → 特征计算 → 评分
    3. 资金检查，生成信号列表
    4. 模拟成交（次日开盘价买入，信号消失/止损时卖出）
    5. 更新持仓和资金

输出指标:
  - 区间总收益率 vs 沪深300基准
  - 年化收益率、Sharpe 比率、最大回撤
  - 胜率、平均持仓天数、交易次数
  - 逐笔交易明细表

输出文件: reports/backtest/bt_20250101_20251231.md
```

---

## 八、资金管理规则

```yaml
# config.yaml 示例
capital:
  total: 200000           # 总资金（元）
  max_position_pct: 0.15  # 单股最大仓位占比
  min_order_value: 2000   # 最小下单金额（低于此不操作）
  score_tiers:            # 评分分档 → 仓位建议
    high:   { min_score: 7,  position_pct: 0.15 }
    medium: { min_score: 4,  position_pct: 0.08 }
    low:    { min_score: 2,  position_pct: 0.04 }
  stop_loss_pct: -0.08    # 止损线 -8%
  take_profit_pct: 0.20   # 止盈线 +20%
```

**买不起判断逻辑：**
- `单股预算 = total × max_position_pct`（默认 3 万）
- `最小购买金额 = stock_price × 100`（A 股最小 1 手）
- 若 `最小购买金额 > 单股预算` → 报告中标注⚠️并说明原因
- 若 `最小购买金额 > total`（买一手都不够）→ 直接过滤，不展示

---

## 九、项目文件结构

```
stocks/
├── docs/
│   └── design.md                    # 本文件
│
├── config/
│   └── config.yaml                  # 全局配置
│
├── data/
│   ├── universe.py                  # 全市场股票池 + 分层过滤
│   ├── fetcher.py                   # akshare 数据抓取（增量）
│   ├── cache.py                     # SQLite 本地缓存管理
│   └── db/                          # 数据库文件目录（git ignore）
│
├── features/
│   ├── technical.py                 # 技术指标（MA/MACD/RSI/布林/量价）
│   ├── fundamental.py               # 基本面（PE/PB/ROE/净利润增速）
│   ├── market.py                    # 市场情绪（北向/融资/涨跌比/板块）
│   └── pipeline.py                  # 特征流水线（统一调用入口）
│
├── scoring/
│   ├── base.py                      # BaseScorer / EnsembleScorer 接口
│   ├── rule_based.py                # 规则评分器
│   ├── lgbm_scorer.py               # LightGBM 评分器
│   ├── sklearn_scorer.py            # Sklearn 通用评分器（预留）
│   └── models/                      # 训练好的模型文件（.pkl/.txt）
│
├── portfolio/
│   ├── capital.py                   # 资金管理 + 仓位建议
│   └── risk.py                      # 止损/止盈逻辑
│
├── backtest/
│   ├── engine.py                    # 回测主引擎
│   ├── metrics.py                   # 收益/风险指标计算
│   └── simulator.py                 # 成交模拟（含滑点/手续费）
│
├── llm/
│   ├── base.py                      # BaseLLM 抽象接口
│   ├── factory.py                   # LLMFactory 工厂类
│   ├── analyst.py                   # 股票分析师逻辑（prompt 管理）
│   └── providers/
│       ├── claude.py                # Anthropic Claude
│       ├── kimi.py                  # Moonshot Kimi
│       ├── glm.py                   # Zhipu GLM
│       └── deepseek.py              # DeepSeek
│
├── report/
│   ├── daily.py                     # 日报生成器
│   ├── backtest_report.py           # 回测报告生成器
│   └── templates/
│       ├── daily.md.j2              # 日报 Jinja2 模板
│       └── backtest.md.j2           # 回测报告模板
│
├── reports/                         # 输出目录（git ignore）
│   ├── daily/                       # 每日报告
│   └── backtest/                    # 回测报告
│
├── main.py                          # 实盘日报主入口
├── backtest.py                      # 回测入口
├── train.py                         # 模型训练入口
├── requirements.txt                 # 依赖
├── scheduler.sh                     # cron/launchd 配置
└── .env.example                     # API Key 配置示例
```

---

## 十、技术栈

| 层次 | 技术 | 版本要求 | 说明 |
|------|------|----------|------|
| 数据 | akshare | ≥ 1.12 | 免费 A 股全量数据 |
| 存储 | SQLite + pandas | — | 轻量本地持久化 |
| 特征 | pandas-ta | ≥ 0.3 | 纯 Python 技术指标 |
| 模型 | lightgbm | ≥ 4.0 | CPU 高效，30s 内完成训练 |
| LLM(Claude) | anthropic | ≥ 0.40 | 主力 LLM |
| LLM(其他) | openai | ≥ 1.0 | Kimi/GLM/DeepSeek 均兼容 OpenAI SDK |
| 报告 | jinja2 | ≥ 3.0 | Markdown 模板渲染 |
| 调度 | schedule / launchd | — | 每日收盘后定时执行 |

---

## 十一、开发路线

| 阶段 | 内容 | 交付物 |
|------|------|--------|
| Phase 1 | 数据层 + 特征层 | 全市场数据落盘、指标可计算 |
| Phase 2 | 规则评分 + 资金层 | 第一版日报可输出 |
| Phase 3 | 回测引擎 | 策略历史验证报告 |
| Phase 4 | LightGBM 评分器 | ML 信号接入，回测对比提升 |
| Phase 5 | 多 LLM 支持 | 日报质量提升，provider 可切换 |

---

## 十二、风险与免责

> 本系统输出仅为辅助参考，不构成投资建议。A 股市场存在较大不确定性，历史回测结果不代表未来收益。请结合自身风险承受能力谨慎决策。
