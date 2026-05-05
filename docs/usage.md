# A股智能投资助手 — 使用指南

> 本文档覆盖：环境安装、首次配置、每日使用、回测、模型训练、定时任务配置

---

## 目录

1. [环境要求](#1-环境要求)
2. [安装步骤](#2-安装步骤)
3. [首次配置](#3-首次配置)
4. [初始化数据](#4-初始化数据)
5. [生成每日报告](#5-生成每日报告)
6. [回测策略](#6-回测策略)
7. [训练 ML 模型](#7-训练-ml-模型)
8. [配置定时任务](#8-配置定时任务)
9. [切换 LLM Provider](#9-切换-llm-provider)
10. [调整策略参数](#10-调整策略参数)
11. [常见问题](#11-常见问题)

---

## 1. 环境要求

| 项目 | 要求 |
|------|------|
| 操作系统 | macOS（Apple Silicon 或 Intel） |
| Python | 3.12+ |
| uv | 已安装（见下节） |
| 磁盘空间 | 约 3GB（依赖 + 3年历史数据） |
| 网络 | 需要访问 akshare 数据源和 LLM API |

---

## 2. 安装步骤

### 2.1 安装 uv

```bash
brew install uv
```

### 2.2 安装系统依赖（LightGBM 需要 OpenMP）

```bash
brew install libomp
```

> **说明：** 不安装 libomp 会导致 `import lightgbm` 报错。

### 2.3 克隆/进入项目目录

```bash
cd /Users/hailun/_code/stocks
```

### 2.4 安装 Python 依赖

```bash
uv sync
```

uv 会自动创建 `.venv` 虚拟环境并安装全部依赖，无需手动 `pip install`。

### 2.5 验证安装

```bash
uv run python -c "import pandas, lightgbm, akshare, anthropic; print('OK')"
```

输出 `OK` 即表示环境正常。

---

## 3. 首次配置

### 3.1 配置 API Keys

```bash
cp .env.example .env
```

编辑 `.env`，填入你需要使用的 LLM 的 API Key：

```bash
# 按需填写，不使用的可留空
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxx    # Claude（推荐）
KIMI_API_KEY=sk-xxxxxxxxxx             # Kimi（月之暗面）
GLM_API_KEY=xxxxxxxxxx.xxxxxxxxxx      # 智谱 GLM
DEEPSEEK_API_KEY=sk-xxxxxxxxxx         # DeepSeek
```

> **至少填一个**，推荐优先使用 Claude 或 DeepSeek。

### 3.2 修改资金配置

编辑 `config/config.yaml`，按实际情况修改：

```yaml
capital:
  total: 200000        # 你的实际可用资金（元）
  max_position_pct: 0.15  # 单股最大仓位 15%
  stop_loss_pct: -0.08    # 止损线 -8%
  take_profit_pct: 0.20   # 止盈线 +20%
```

### 3.3 选择 LLM Provider

```yaml
llm:
  provider: claude     # claude | kimi | glm | deepseek
```

---

## 4. 初始化数据

**首次运行必须先初始化数据**，将历史行情下载到本地。

### 4.1 快速初始化（推荐，约 5-10 分钟）

下载沪深300成分股样本（约100只）用于功能验证：

```bash
uv run python init_data.py --codes top100
```

### 4.2 全市场初始化（完整模式，约 1-2 小时）

下载全市场 5000+ 只股票的历史数据：

```bash
uv run python init_data.py --codes all
```

> **提示：** akshare 有请求频率限制，全市场下载耗时较长，建议在后台运行或睡前执行。

### 4.3 查看缓存状态

```bash
uv run python -c "
from data.cache import CacheManager
c = CacheManager()
codes = c.get_cached_codes()
print(f'已缓存股票数：{len(codes)}')
"
```

---

## 5. 生成每日报告

### 5.1 基本用法

```bash
# 生成今日报告（含 LLM 分析）
uv run python main.py

# 生成今日报告（纯规则，不调用 LLM，速度快）
uv run python main.py --no-llm

# 先更新数据再生成报告（推荐每日使用）
uv run python main.py --update-data
```

### 5.2 指定日期

```bash
# 生成指定日期的报告（用于复盘）
uv run python main.py --date 2026-02-28
```

### 5.3 指定 LLM Provider

```bash
# 临时使用 Kimi 生成报告（不修改配置文件）
uv run python main.py --provider kimi
```

### 5.4 查看报告

报告保存在 `reports/daily/` 目录，文件名为日期：

```
reports/daily/
└── 2026-03-01.md   ← 今日报告
```

用任意 Markdown 阅读器打开，推荐 [Typora](https://typora.io/) 或 VS Code。

### 5.5 报告内容说明

```
# A股投资日报 2026-03-01

## 市场概览
市场情绪、北向资金、涨跌比等整体指标

## 推荐买入
| 股票 | 评分 | 现价 | 建议仓位 | 建议金额 | 建议股数 |
每只股票的详细分析（LLM 生成）

## 关注（资金不足）
买1手超出单股预算的标的，仅展示不推荐

## 已过滤（单手超过总资金）
完全买不起的标的，供参考

## 风险提示
当日风险提示（LLM 生成）
```

---

## 6. 回测策略

回测功能可以验证当前策略在历史数据上的表现。

### 6.1 基本用法

```bash
# 回测 2025 年全年
uv run python backtest.py --start 2025-01-01 --end 2025-12-31

# 指定资金（覆盖配置文件）
uv run python backtest.py --start 2025-01-01 --end 2025-12-31 --capital 300000

# 指定报告输出路径
uv run python backtest.py --start 2025-01-01 --end 2025-12-31 \
    --output reports/backtest/my_backtest.md
```

### 6.2 回测结果解读

```
回测完成: 2025-01-01 → 2025-12-31
初始资金: ¥200,000
最终价值: ¥248,000
总收益率: 24.00%
年化收益: 24.00%
最大回撤: -12.50%
Sharpe:   1.235
基准收益: 12.30%    ← 沪深300同期表现
超额Alpha: 11.70%
```

回测报告保存在 `reports/backtest/` 目录，包含：
- 绩效指标（Sharpe、最大回撤、Alpha 等）
- 资金曲线（按日展示）
- 逐笔交易明细

### 6.3 调整回测参数

编辑 `config/config.yaml`：

```yaml
backtest:
  commission_rate: 0.0003   # 手续费率（双边合计，默认万三）
  stamp_duty: 0.001         # 印花税（卖出单向，默认千一）
  slippage: 0.002           # 滑点（默认千二）
  benchmark: sh000300       # 基准指数（沪深300）
```

---

## 7. 训练 ML 模型

当积累了一定历史数据后，可以训练 LightGBM 模型来增强评分效果。

### 7.1 训练模型

```bash
# 使用近 3 年数据训练，预测未来 5 日涨跌
uv run python train.py --start 2023-01-01

# 预测未来 10 日
uv run python train.py --start 2023-01-01 --forward-days 10

# 指定模型输出路径
uv run python train.py --output scoring/models/lgbm_v2.txt
```

> **MacBook Air 性能参考：** 500 只股票、2 年数据、`--forward-days 5`，训练约 1-3 分钟。

### 7.2 启用模型

训练完成后，修改 `config/config.yaml`：

```yaml
scoring:
  mode: ensemble       # rule | lgbm | ensemble（推荐）
  ensemble_weights:
    rule: 0.5          # 规则权重
    lgbm: 0.5          # 模型权重
```

### 7.3 模型迭代建议

| 场景 | 推荐配置 |
|------|---------|
| 刚开始，无历史数据 | `mode: rule` |
| 有 6 个月以上数据 | `mode: lgbm` |
| 有 1 年以上数据 | `mode: ensemble`（rule 0.4 + lgbm 0.6） |
| 数据充足，模型稳定 | `mode: ensemble`（rule 0.3 + lgbm 0.7） |

---

## 8. 配置定时任务

### 8.1 安装（每日 17:30 自动运行）

```bash
bash scheduler.sh install
```

安装后，每个工作日 17:30（收盘后数据就绪）会自动：
1. 更新当日行情数据
2. 生成投资日报到 `reports/daily/`

### 8.2 常用命令

```bash
# 查看定时任务状态和最近日志
bash scheduler.sh status

# 立即执行一次（测试）
bash scheduler.sh run

# 卸载定时任务
bash scheduler.sh remove
```

### 8.3 修改执行时间

编辑 `scheduler.sh`，修改顶部的时间变量：

```bash
HOUR=18     # 改为 18:00 执行
MINUTE=00
```

然后重新安装：

```bash
bash scheduler.sh remove
bash scheduler.sh install
```

### 8.4 日志查看

```bash
# 查看最近执行日志
cat logs/stdout.log

# 查看错误日志
cat logs/stderr.log
```

---

## 9. 切换 LLM Provider

### 方式一：修改配置文件（持久生效）

```yaml
# config/config.yaml
llm:
  provider: kimi     # 改为 kimi
```

### 方式二：命令行参数（单次生效）

```bash
uv run python main.py --provider glm
```

### 各 Provider 特点

| Provider | 优势 | 适用场景 |
|----------|------|---------|
| `claude` | 分析质量最高，英中文俱佳 | 主力使用 |
| `kimi` | 中文理解强，支持长文本 | Claude 备用 |
| `glm` | 免费额度多，响应快 | 高频测试 |
| `deepseek` | 推理能力强，成本低 | 性价比优先 |

### 配置新 Provider 的 API Key

1. 在 `.env` 文件添加对应的 Key
2. 在 `config/config.yaml` 修改 `llm.provider`

---

## 10. 调整策略参数

所有策略参数均在 `config/config.yaml` 中配置，无需修改代码。

### 技术指标参数

```yaml
technical:
  ma_short: 5          # 短期均线（默认5日）
  ma_mid: 20           # 中期均线（默认20日）
  rsi_oversold: 30     # RSI 超卖阈值（越低越严格）
  rsi_overbought: 70   # RSI 超买阈值
```

### 推荐标的数量

```yaml
scoring:
  top_n: 20            # 每日最多推荐标的数
  min_score_to_show: 2.0  # 低于此分数不展示
```

### 全市场过滤门槛

```yaml
universe:
  min_avg_volume_10d: 30000000   # 最低日均成交额（3000万）
  min_market_cap: 500000000      # 最低市值（5亿）
  max_pe_ratio: 200              # 最高PE倍数
```

---

## 11. 常见问题

### Q: 运行 `uv run python main.py` 提示 "No stocks in universe"

**原因：** 本地没有缓存数据。

**解决：** 先运行 `uv run python init_data.py --codes top100`。

---

### Q: LightGBM 报错 `Library not loaded: libomp.dylib`

**原因：** macOS 上缺少 OpenMP 库。

**解决：**
```bash
brew install libomp
```

---

### Q: 提示 `EnvironmentError: Missing env var: ANTHROPIC_API_KEY`

**原因：** `.env` 文件未配置或 API Key 为空。

**解决：** 编辑 `.env` 填入 Key，或使用 `--no-llm` 跳过 LLM：
```bash
uv run python main.py --no-llm
```

---

### Q: akshare 抓取数据报错或返回空

**原因：** akshare 接口偶尔不稳定，或部分接口已变更。

**解决：**
1. 升级 akshare：`uv run pip install akshare --upgrade`（或直接更新 pyproject.toml 重新 sync）
2. 重试几次，大多数情况是临时网络问题

---

### Q: 报告里推荐的股票太少或为空

**可能原因和解决方法：**

| 原因 | 解决 |
|------|------|
| 过滤条件太严 | 降低 `min_avg_volume_10d` 或 `min_market_cap` |
| 评分阈值太高 | 降低 `min_score_to_show` |
| 资金太少，很多股买不起 | 降低 `min_order_value` 或增加 `total` |
| 市场整体偏弱 | 正常现象，等待时机 |

---

### Q: 回测结果和实盘表现差距大

**正常原因：**
- 回测假设次日开盘成交，实际可能成交价不同
- 回测未考虑涨跌停限制
- 市场情绪难以完全量化

**改善建议：**
- 适当调高滑点假设：`slippage: 0.005`
- 调高手续费：`commission_rate: 0.0005`

---

### Q: 如何更新项目依赖

```bash
# 更新所有依赖到最新版本
uv sync --upgrade

# 更新单个包
uv add akshare --upgrade
```

---

## 快速命令速查

```bash
# 环境
uv sync                              # 安装/更新依赖

# 数据
uv run python init_data.py           # 初始化数据（首次）
uv run python init_data.py --codes all  # 全市场数据

# 日报
uv run python main.py                # 今日报告（含LLM）
uv run python main.py --no-llm      # 今日报告（纯规则，快）
uv run python main.py --update-data # 更新数据+生成报告

# 回测
uv run python backtest.py --start 2025-01-01 --end 2025-12-31

# 模型训练
uv run python train.py --start 2023-01-01

# 定时任务
bash scheduler.sh install            # 安装每日定时任务
bash scheduler.sh status             # 查看状态
bash scheduler.sh run                # 立即执行一次
bash scheduler.sh remove             # 卸载
```
