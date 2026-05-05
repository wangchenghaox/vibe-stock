# A股智能投资助手 — Code Review 报告

**Review 日期**: 2026-03-06  
**Reviewer**: Kimi (小钻风)  
**项目路径**: `/Users/hailun/_code/stocks`

---

## 一、总体评价

这是一个**架构清晰、设计合理**的量化投资系统。代码整体质量较高，分层架构良好，接口设计规范，文档完善。系统在 MacBook Air 本地运行，充分考虑了资源限制，是一个实用的个人投资辅助工具。

### 亮点
- ✅ 清晰的分层架构（数据 → 特征 → 评分 → 资金 → LLM → 报告）
- ✅ 良好的抽象设计（BaseScorer、BaseLLM 等接口）
- ✅ 完善的回测机制，防止未来数据泄漏
- ✅ 多 LLM Provider 支持，便于切换
- ✅ 资金硬约束设计，避免"买不起"的尴尬推荐
- ✅ 详细的文档（CLAUDE.md、design.md、usage.md）

---

## 二、架构设计（优秀）

### 2.1 分层架构

```
Data Layer → Feature Layer → Scoring Layer → Capital Layer → LLM Layer → Report Layer
```

**评价**: 分层合理，职责清晰，数据流向明确。

### 2.2 关键设计模式

| 模式 | 实现 | 评价 |
|------|------|------|
| **策略模式** | `BaseScorer` + `RuleBasedScorer`/`LGBMScorer`/`EnsembleScorer` | 优秀，便于扩展新评分器 |
| **工厂模式** | `LLMFactory` | 良好，支持延迟加载和单例 |
| **模板方法** | `BaseLLM` | 良好，统一接口规范 |

---

## 三、代码质量分析

### 3.1 优秀实践 👍

#### 3.1.1 接口抽象规范
```python
# scoring/base.py
class BaseScorer(ABC):
    @abstractmethod
    def score(self, features: pd.DataFrame) -> pd.Series:
        """输出值域 [-10, 10]，NaN 表示跳过"""
```
- 明确的接口契约，输出范围清晰

#### 3.1.2 防止未来数据泄漏
```python
# backtest/engine.py
stock_features, market_features = build_feature_matrix(
    codes, self.cache, as_of_date=trade_date  # 只用截止该日的数据
)
```
- 回测时严格使用 point-in-time 数据，避免 look-ahead bias

#### 3.1.3 完善的错误处理
```python
# llm/analyst.py
def analyze_stock(...):
    try:
        return self.llm.simple_chat(prompt, _SYSTEM_PROMPT)
    except Exception as e:
        logger.warning(f"LLM analysis failed for {rec.code}: {e}")
        return self._fallback_analysis(rec)  # 有降级方案
```
- LLM 调用失败时有 fallback 机制，保证系统可用性

#### 3.1.4 配置驱动设计
- 几乎所有参数都放到 `config/config.yaml`
- 策略调整无需改代码，只需改配置

### 3.2 待改进问题 ⚠️

#### 问题 1: 评分历史清理逻辑有潜在 Bug

**位置**: `backtest/engine.py` (约第 190 行)

```python
# 当前代码
score_history[code].append(s)
if len(score_history[code]) > REDUCE_CONFIRM_DAYS:
    score_history[code].pop(0)
```

**问题**: 清仓后 `score_history` 未清理，可能导致：
1. 内存持续增长（长期回测时）
2. 股票重新买入时历史评分混杂

**建议修复**:
```python
# 清仓时清理历史
if action == "sell":
    del positions[code]
    score_history.pop(code, None)  # 新增清理
    last_reduce_date.pop(code, None)
```

---

#### 问题 2: 回测引擎中持仓删除后仍可能访问

**位置**: `backtest/engine.py` (约第 150-160 行)

```python
# 更新评分历史
for code in list(positions.keys()):  # 用 list() 包装是正确做法 ✅
    s = float(scores.get(code, 0))
    if code not in score_history:
        score_history[code] = []
    score_history[code].append(s)
```

**问题**: 虽然在遍历 `positions` 时用了 `list()`，但如果在遍历过程中修改 `positions`，可能存在逻辑混乱。

**建议**: 将评分历史更新逻辑移到持仓处理之后，或确保遍历和修改分离。

---

#### 问题 3: `fetch_fundamental` 数据列缺失

**位置**: `data/fetcher.py` (约第 140 行)

```python
rows.append({
    "code": code,
    "report_date": str(latest.get("日期", today))[:10],
    "roe": safe_float(latest.get("净资产收益率(%)")),
    "net_profit_yoy": safe_float(latest.get("净利润增长率(%)")),
    "pe_ttm": float("nan"),    # 暂无可靠来源 ❌
    "pb": float("nan"),
    # ...
})
```

**问题**: `pe_ttm` 和 `pb` 始终为 NaN，但 `features/fundamental.py` 依赖这些字段进行评分。

**影响**: 基本面评分中 `pe_score` 和 `pb_score` 几乎无效。

**建议**:
1. 使用 akshare 的 `stock_a_lg_indicator` 或 `stock_valuation_baidu` 接口获取估值数据
2. 或在 `fundamental.py` 中处理全为 NaN 的情况，给出 warning

---

#### 问题 4: MACD 金叉判断逻辑过于简单

**位置**: `features/technical.py` (约第 120 行)

```python
# 当前代码
features["macd_golden"] = int(features["macd_hist"] > 0)
```

**问题**: 仅用 MACD histogram > 0 判断金叉，可能误判。

**建议**: 使用真正的金叉判断（DIF 上穿 DEA）:
```python
dif = df["macd"].values
dea = df["macd_signal"].values
golden_cross = (dif[-1] > dea[-1]) and (dif[-2] <= dea[-2])
```

---

#### 问题 5: 异常处理不够精细

**位置**: 多处

**示例**: `data/fetcher.py` 中的 `except Exception` 捕获太宽泛

```python
try:
    df = ak.stock_zh_a_hist(...)
except Exception as e:
    # 没有区分不同类型的错误
    logger.warning(f"Failed to fetch daily for {code}: ...")
```

**建议**: 区分网络错误、数据不存在、API 变更等不同情况，给予不同的重试策略。

---

#### 问题 6: 并发性能未优化

**位置**: `data/fetcher.py` `batch_fetch_daily`

**现状**: 串行下载，每只股 sleep 1 秒，全市场 5000+ 股需要 1.5 小时以上。

**建议**: 使用 `concurrent.futures` 或 `asyncio` 实现并发下载（注意 akshare 的限流）：
```python
from concurrent.futures import ThreadPoolExecutor, as_completed

with ThreadPoolExecutor(max_workers=5) as executor:
    futures = {executor.submit(fetch_daily, code): code for code in batch}
    for future in as_completed(futures):
        code = futures[future]
        try:
            result = future.result()
        except Exception as e:
            logger.error(f"Failed to fetch {code}: {e}")
```

---

#### 问题 7: 数据一致性问题

**位置**: `features/pipeline.py`

```python
tech_df = compute_technical_features(codes, cache, as_of_date)
fund_df = compute_fundamental_features(codes, cache, as_of_date)

# 合并
stock_features = tech_df.join(fund_df, how="outer")
```

**问题**: `how="outer"` 会导致技术特征和基本面特征不完全对齐的股票也保留，可能导致一方特征缺失。

**建议**: 根据业务需求选择 `how="inner"` 或明确处理缺失值：
```python
# 方案 1: 只保留两边都有的
stock_features = tech_df.join(fund_df, how="inner")

# 方案 2: 保留所有，但检查缺失率
if stock_features.isnull().sum().sum() > threshold:
    logger.warning("High missing value rate in features")
```

---

#### 问题 8: 回测时 `MIN_TRADE_VALUE` 硬编码

**位置**: `backtest/engine.py` (约第 160 行)

```python
MIN_TRADE_VALUE = 500  # 硬编码
```

**问题**: 与 `capital.py` 中的 `min_order_value` 配置重复且可能不一致。

**建议**: 统一从配置读取：
```python
min_trade_value = self.cfg["capital"]["min_order_value"]
```

---

#### 问题 9: 日志级别配置单一

**位置**: `main.py`、`train.py` 等入口文件

```python
logging.basicConfig(level=logging.INFO, ...)
```

**问题**: 无法通过配置调整日志级别，调试时需要修改代码。

**建议**: 支持命令行参数或环境变量控制：
```python
level = os.getenv("LOG_LEVEL", "INFO")
logging.basicConfig(level=getattr(logging, level), ...)
```

---

#### 问题 10: LLM Prompt 缺乏版本管理

**位置**: `llm/analyst.py`

**问题**: Prompt 直接写在代码中，修改后无法追踪效果变化。

**建议**: 将 Prompt 模板放到单独文件（如 `prompts/stock_analysis.txt`），支持 A/B 测试：
```python
# prompts/stock_analysis_v1.txt
# prompts/stock_analysis_v2.txt

prompt = load_prompt(f"stock_analysis_{config['llm']['prompt_version']}.txt")
```

---

## 四、安全与健壮性

### 4.1 安全问题

| 问题 | 风险等级 | 说明 |
|------|---------|------|
| API Key 存储 | 🟡 中 | 存储在 `.env` 文件，需确保 `.gitignore` 已配置 ✅ |
| 无输入验证 | 🟡 中 | `main.py --date` 等参数未验证格式 |
| 无熔断机制 | 🟢 低 | LLM/API 连续失败时无自动降级 |

### 4.2 建议

1. **参数验证**:
```python
from datetime import datetime

def validate_date(date_str: str) -> str:
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
        return date_str
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid date format: {date_str}")

parser.add_argument("--date", type=validate_date, ...)
```

2. **API 熔断器**:
```python
class CircuitBreaker:
    """连续失败 N 次后熔断，等待 M 分钟后恢复"""
    def __init__(self, failure_threshold=5, recovery_timeout=300):
        ...
```

---

## 五、测试建议

当前项目**无测试套件**，建议优先补充以下测试：

### 5.1 单元测试（高优先级）

```python
# tests/test_scoring.py
def test_rule_based_scorer_output_range():
    scorer = RuleBasedScorer()
    features = pd.DataFrame({...})
    scores = scorer.score(features)
    assert scores.min() >= -10
    assert scores.max() <= 10

# tests/test_capital.py  
def test_capital_manager_filters_expensive_stocks():
    mgr = CapitalManager()
    rec = mgr.evaluate("000001", "平安银行", 8.0, 3000.0)  # 股价3000元
    assert rec.status == OrderStatus.SKIP_TOO_EXPENSIVE
```

### 5.2 集成测试（中优先级）

```python
# tests/test_pipeline.py
def test_end_to_end_backtest():
    engine = BacktestEngine(capital=100000)
    result = engine.run("2025-01-01", "2025-01-31")
    assert "metrics" in result
    assert result["metrics"]["sharpe_ratio"] is not None
```

### 5.3 数据质量测试（中优先级）

```python
# tests/test_data_quality.py
def test_no_future_data_leak():
    """确保特征计算不使用未来数据"""
    ...
```

---

## 六、性能优化建议

### 6.1 数据层优化

| 优化项 | 当前 | 建议 | 预期收益 |
|--------|------|------|---------|
| 日线存储 | Parquet 单文件 | 按年/月分区 | 查询速度 +50% |
| 数据下载 | 串行 | 并发 (5-10) | 速度 +5x |
| 特征计算 | 逐股循环 | 向量化/Numba | 速度 +3x |

### 6.2 特征计算优化

```python
# 当前: 逐股循环
for code in codes:
    daily = cache.load_daily(code)
    feat = compute(daily)

# 优化: 批量读取（如果内存允许）
all_data = pd.concat([cache.load_daily(c) for c in codes])
feats = all_data.groupby("code").apply(compute_vectorized)
```

---

## 七、可维护性建议

### 7.1 代码规范

- **类型注解**: 已在多数地方使用，继续保持 ✅
- **文档字符串**: 主要函数都有 docstring，良好 ✅
- **常量命名**: 建议将魔法数字提取为常量

### 7.2 项目结构

```
建议新增:
├── tests/                  # 测试目录（缺失！）
├── scripts/                # 工具脚本
│   ├── verify_data.py      # 数据验证
│   └── benchmark.py        # 性能基准
├── notebooks/              # 分析笔记本
│   └── feature_analysis.ipynb
└── docs/
    └── api_reference.md    # API 文档
```

---

## 八、总结与优先级

### 高优先级（建议 1 周内修复）

1. **修复 `pe_ttm` 和 `pb` 数据获取** — 影响基本面评分准确性
2. **添加清仓时的 `score_history` 清理** — 潜在内存泄漏
3. **统一 `MIN_TRADE_VALUE` 配置** — 避免配置不一致
4. **添加基础单元测试** — 防止回归

### 中优先级（建议 1 月内完成）

5. 优化 MACD 金叉判断逻辑
6. 实现并发数据下载
7. 添加参数验证
8. 实现 API 熔断机制

### 低优先级（建议未来迭代）

9. Prompt 版本管理
10. 数据分区存储优化
11. 完整的 API 文档
12. 交互式配置向导

---

## 九、最终评分

| 维度 | 评分 (1-10) | 说明 |
|------|-------------|------|
| **架构设计** | 9 | 分层清晰，接口规范 |
| **代码质量** | 7 | 整体良好，部分细节待优化 |
| **文档完整度** | 9 | 非常详细，CLAUDE.md 是亮点 |
| **测试覆盖** | 2 | 无测试，急需补充 |
| **可维护性** | 7 | 配置驱动，但缺少测试 |
| **性能优化** | 6 | 有优化空间，特别是数据下载 |
| **安全健壮** | 7 | 基本完善，缺少熔断机制 |
| **综合评分** | **6.7** | 良好，有提升空间 |

---

## 十、Review 结语

这是一个**设计精良、用心打造**的量化投资系统。架构层面的设计非常到位，代码风格统一，文档详尽。主要改进点集中在：

1. **测试缺失** — 这是最大的短板
2. **数据完整性** — PE/PB 获取需要修复
3. **性能优化** — 数据下载可以大幅提速

建议在继续添加新功能之前，优先补充测试用例和修复数据获取问题。这将大大提高系统的可靠性和可维护性。

---

*Review by 小钻风 🏔️*  
*大王叫我来巡山，我把代码看一看~*
