# A股智能投资助手 - 使用手册

## 目录
1. [首次安装](#首次安装)
2. [日常使用](#日常使用)
3. [回测验证](#回测验证)
4. [模型训练](#模型训练)
5. [自动化部署](#自动化部署)
6. [结果查看](#结果查看)
7. [常见问题](#常见问题)

---

## 首次安装

### 步骤1：环境准备

```bash
# 确保已安装 uv（Python包管理器）
# macOS/Linux:
curl -LsSf https://astral.sh/uv/install.sh | sh

# 或使用 pip:
pip install uv
```

### 步骤2：安装依赖

```bash
cd /path/to/stocks
uv sync
```

### 步骤3：配置API密钥（可选）

```bash
# 复制配置模板
cp .env.example .env

# 编辑 .env 文件
# TUSHARE_TOKEN=your_token_here  # 可选，用于获取更全面的财务数据
```

### 步骤4：初始化数据

**快速模式（推荐首次使用）：**
```bash
# 只下载CSI300成分股数据，约10分钟
uv run python init_data.py --codes top100
```

**完整模式：**
```bash
# 下载全市场5000+股票数据，约1-2小时
uv run python init_data.py --codes all
```

初始化完成后，数据存储在：
- `data/db/stocks.db` - SQLite数据库
- `data/db/parquet/` - 日线行情数据

---

## 日常使用

### 生成今日投资报告

```bash
# 基础用法
uv run python main.py
```

**输出位置：** `reports/daily/report_YYYYMMDD.md`

**报告内容：**
- 推荐买入的股票（评分排序）
- 每只股票的详细分析
- 风险提示
- 市场环境判断

### 高级用法

```bash
# 指定日期生成报告
uv run python main.py --date 2026-02-28

# 先更新数据再生成报告
uv run python main.py --update-data

# 不使用LLM（更快，只有评分）
uv run python main.py --no-llm

# 切换LLM提供商
uv run python main.py --provider kimi  # 或 glm, deepseek
```

### 查看报告

```bash
# 查看最新报告
cat reports/daily/report_$(date +%Y%m%d).md

# 或使用任意Markdown阅读器打开
open reports/daily/report_$(date +%Y%m%d).md
```

---

## 回测验证

### 基础回测

```bash
# 回测2025年（牛市）
uv run python backtest.py --start 2025-01-01 --end 2025-12-31

# 回测2024年（震荡市）
uv run python backtest.py --start 2024-01-01 --end 2024-12-31

# 回测2023-2025完整周期
uv run python backtest.py --start 2023-01-01 --end 2025-12-31
```

**输出位置：** `reports/backtest/bt_YYYYMMDD_YYYYMMDD.md`

### 自定义回测

```bash
# 自定义初始资金
uv run python backtest.py --start 2025-01-01 --end 2025-12-31 --capital 300000

# 回测特定月份
uv run python backtest.py --start 2025-09-01 --end 2025-09-30
```

### 查看回测报告

```bash
# 查看最新回测报告
ls -lt reports/backtest/ | head -5

# 打开报告
cat reports/backtest/bt_20250101_20251231.md
```

**报告内容：**
- 总收益率、年化收益、最大回撤、Sharpe比率
- 资金曲线（关键时间点）
- 完整交易记录
- 持仓明细

---

## 模型训练

### 训练XGBoost模型（推荐）

```bash
# 首次训练（需要3小时准备数据）
uv run python train_xgboost.py --start 2023-01-01 --end 2025-12-31 --forward-days 10

# 第二次训练（使用缓存，秒级完成）
uv run python train_xgboost.py --use-cache --output scoring/models/xgb_v2.json
```

**模型保存位置：** `scoring/models/xgb_enhanced.json`

### 训练LightGBM模型

```bash
uv run python train.py --start 2023-01-01 --end 2025-12-31 --forward-days 10
```

**模型保存位置：** `scoring/models/lgbm_v4.txt`

### 切换模型

编辑 `config/config.yaml`：

```yaml
scoring:
  mode: xgb        # rule | lgbm | xgb | ensemble
  # 或使用ensemble模式
  mode: ensemble
  ensemble_weights:
    rule: 0.35
    lgbm: 0.65
```

---

## 自动化部署

### 安装定时任务

```bash
# 安装（每日17:30自动执行）
bash scheduler_update.sh install
```

定时任务会自动：
1. 更新股票数据
2. 生成投资报告
3. 保存到 `reports/daily/`

### 管理定时任务

```bash
# 查看运行状态
bash scheduler_update.sh status

# 查看最近10条日志
bash scheduler_update.sh status

# 手动执行一次
bash scheduler_update.sh run

# 卸载定时任务
bash scheduler_update.sh uninstall
```

### 日志位置

```bash
# 查看定时任务日志
tail -f ~/Library/Logs/stocks_update.log
```

---

## 结果查看

### 推荐使用流程

**每日流程：**
1. 等待17:30定时任务执行完成
2. 查看今日报告：`reports/daily/report_YYYYMMDD.md`
3. 根据报告中的推荐股票和分析做决策

**周末流程：**
1. 运行回测验证策略：`uv run python backtest.py --start 2025-01-01 --end 2025-12-31`
2. 查看回测报告：`reports/backtest/bt_20250101_20251231.md`
3. 根据回测结果调整 `config/config.yaml` 参数

### 报告解读

**日报示例：**
```markdown
# 投资建议 (2026-03-08)

## 推荐买入

### 1. 平安银行 (000001) - 评分: 8.5
- 技术面：突破MA20，MACD金叉
- 基本面：ROE 15.2%，净利润增速 12%
- 建议仓位：15%
- 止损位：-8%

### 2. 万科A (000002) - 评分: 7.8
...
```

**回测报告示例：**
```markdown
# 回测报告

**回测区间：** 2025-01-01 → 2025-12-31
**初始资金：** ¥200,000
**最终价值：** ¥389,466

## 绩效指标
| 指标 | 数值 |
|------|------|
| 总收益率 | 94.98% |
| 年化收益 | 100.44% |
| 最大回撤 | -10.83% |
| Sharpe比率 | 3.374 |
```

---

## 常见问题

### Q1: 首次运行报错 "No module named 'xxx'"

**解决：**
```bash
uv sync  # 重新安装依赖
```

### Q2: 数据更新失败

**解决：**
```bash
# 检查网络连接
ping www.baidu.com

# 手动更新数据
uv run python -c "from data.fetcher import DataFetcher; from data.cache import CacheManager; DataFetcher(CacheManager()).update_all()"
```

### Q3: 报告中没有推荐股票

**原因：** 当前市场环境不佳，或筛选条件过严

**解决：**
编辑 `config/config.yaml`，降低筛选阈值：
```yaml
scoring:
  min_score_to_show: -5  # 从0降低到-5
  top_n: 30              # 从20增加到30
```

### Q4: 回测收益率与实盘不符

**原因：**
1. 回测使用次日开盘价，实盘可能有滑点
2. 回测未考虑停牌、涨跌停等极端情况
3. 交易成本设置可能与实际不符

**建议：** 回测仅供参考，实盘需谨慎

### Q5: 如何调整风险参数

编辑 `config/config.yaml`：
```yaml
capital:
  stop_loss_pct: -0.10      # 止损从-8%放宽到-10%
  max_position_pct: 0.10    # 单股仓位从15%降低到10%
  max_utilization: 0.50     # 资金使用率从70%降低到50%
```

### Q6: 定时任务没有执行

**检查：**
```bash
# 查看定时任务状态
bash scheduler_update.sh status

# 查看系统日志
tail -f ~/Library/Logs/stocks_update.log

# 手动执行测试
bash scheduler_update.sh run
```

---

## 性能参考

### 硬件要求
- CPU: 2核以上
- 内存: 4GB以上
- 磁盘: 5GB可用空间

### 运行时间
- 生成日报：1-2分钟
- 回测1年：10-15分钟
- 回测3年：20-30分钟
- 模型训练（首次）：3-4小时
- 模型训练（使用缓存）：5-10分钟

---

## 技术支持

遇到问题？
1. 查看 `STATUS.md` 了解项目当前状态
2. 查看 `docs/` 目录下的详细文档
3. 检查日志文件排查错误

**祝投资顺利！** 📈
