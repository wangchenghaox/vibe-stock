# 定期数据更新和实盘验证方案

## 一、数据更新方案

### 1.1 更新频率
- **日线数据**: 每个交易日收盘后更新（17:00后）
- **基本面数据**: 每周一次（周末）
- **模型重训练**: 每月一次（月初）

### 1.2 自动化脚本

#### 增量更新脚本 `update_data_incremental.py`
```python
"""增量更新baostock数据"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import baostock as bs
import pandas as pd
from datetime import datetime, timedelta
from data.cache import CacheManager
from tqdm import tqdm

def get_last_trade_date(code):
    """获取本地最后交易日"""
    cache = CacheManager()
    df = cache.load_daily(code)
    if df is None or len(df) == 0:
        return "2023-01-01"
    return df['trade_date'].max()

def update_daily_incremental():
    """增量更新日线数据"""
    bs.login()
    cache = CacheManager()
    codes = cache.get_cached_codes()

    updated = 0
    for code in tqdm(codes, desc="增量更新"):
        last_date = get_last_trade_date(code)
        start_date = (pd.to_datetime(last_date) + timedelta(days=1)).strftime("%Y-%m-%d")

        rs = bs.query_history_k_data_plus(
            code, "date,open,high,low,close,volume,amount,turn",
            start_date=start_date, frequency="d", adjustflag="2"
        )

        data = []
        while (rs.error_code == '0') & rs.next():
            data.append(rs.get_row_data())

        if data:
            new_df = pd.DataFrame(data, columns=rs.fields)
            new_df.columns = ['trade_date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'turnover']
            for col in ['open', 'high', 'low', 'close', 'volume', 'amount', 'turnover']:
                new_df[col] = pd.to_numeric(new_df[col], errors='coerce')

            # 合并旧数据
            old_df = cache.load_daily(code)
            if old_df is not None:
                merged = pd.concat([old_df, new_df]).drop_duplicates(subset=['trade_date'])
                cache.save_daily(code, merged)
            else:
                cache.save_daily(code, new_df)
            updated += 1

    bs.logout()
    print(f"更新完成: {updated}/{len(codes)}只股票")

if __name__ == "__main__":
    update_daily_incremental()
```

#### 定时任务配置 `scheduler_update.sh`
```bash
#!/bin/bash
# 数据更新定时任务

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"

case "$1" in
  daily)
    # 每日增量更新（交易日17:30）
    cd "$SCRIPT_DIR"
    uv run python update_data_incremental.py >> "$LOG_DIR/daily_update.log" 2>&1
    ;;

  weekly)
    # 每周基本面更新（周日00:00）
    cd "$SCRIPT_DIR"
    uv run python fetch_baostock.py >> "$LOG_DIR/weekly_update.log" 2>&1
    ;;

  monthly)
    # 每月模型重训练（每月1日02:00）
    cd "$SCRIPT_DIR"
    END_DATE=$(date -v-1d +%Y-%m-%d)
    uv run python train.py --start 2023-01-01 --end "$END_DATE" --forward-days 10 \
      --output scoring/models/lgbm_baostock.txt >> "$LOG_DIR/monthly_train.log" 2>&1
    ;;

  install)
    # 安装定时任务
    PLIST_DAILY="$HOME/Library/LaunchAgents/com.stocks.daily.plist"
    PLIST_WEEKLY="$HOME/Library/LaunchAgents/com.stocks.weekly.plist"
    PLIST_MONTHLY="$HOME/Library/LaunchAgents/com.stocks.monthly.plist"

    # 每日更新
    cat > "$PLIST_DAILY" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.stocks.daily</string>
    <key>ProgramArguments</key>
    <array>
        <string>$SCRIPT_DIR/scheduler_update.sh</string>
        <string>daily</string>
    </array>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Hour</key>
        <integer>17</integer>
        <key>Minute</key>
        <integer>30</integer>
    </dict>
</dict>
</plist>
EOF

    # 每周更新
    cat > "$PLIST_WEEKLY" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.stocks.weekly</string>
    <key>ProgramArguments</key>
    <array>
        <string>$SCRIPT_DIR/scheduler_update.sh</string>
        <string>weekly</string>
    </array>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Weekday</key>
        <integer>0</integer>
        <key>Hour</key>
        <integer>0</integer>
    </dict>
</dict>
</plist>
EOF

    # 每月训练
    cat > "$PLIST_MONTHLY" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.stocks.monthly</string>
    <key>ProgramArguments</key>
    <array>
        <string>$SCRIPT_DIR/scheduler_update.sh</string>
        <string>monthly</string>
    </array>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Day</key>
        <integer>1</integer>
        <key>Hour</key>
        <integer>2</integer>
    </dict>
</dict>
</plist>
EOF

    launchctl load "$PLIST_DAILY"
    launchctl load "$PLIST_WEEKLY"
    launchctl load "$PLIST_MONTHLY"
    echo "定时任务已安装"
    ;;

  status)
    launchctl list | grep com.stocks
    ;;

  *)
    echo "用法: $0 {daily|weekly|monthly|install|status}"
    exit 1
    ;;
esac
```

### 1.3 数据质量监控

#### 监控脚本 `monitor_data_quality.py`
```python
"""数据质量监控"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from data.cache import CacheManager
import pandas as pd
from datetime import datetime, timedelta

def check_data_quality():
    cache = CacheManager()
    codes = cache.get_cached_codes()

    issues = []
    today = datetime.now().date()
    expected_last_date = today - timedelta(days=3)  # 允许3天延迟

    for code in codes:
        df = cache.load_daily(code)
        if df is None or len(df) == 0:
            issues.append(f"{code}: 无数据")
            continue

        last_date = pd.to_datetime(df['trade_date'].max()).date()
        if last_date < expected_last_date:
            issues.append(f"{code}: 数据过期 (最后日期: {last_date})")

        if df['close'].isna().sum() > 0:
            issues.append(f"{code}: 存在空值")

    if issues:
        print(f"发现{len(issues)}个数据质量问题:")
        for issue in issues[:20]:
            print(f"  - {issue}")
    else:
        print("数据质量检查通过")

    return len(issues)

if __name__ == "__main__":
    check_data_quality()
```

## 二、实盘验证方案

### 2.1 模拟盘阶段（1-2个月）

#### 目标
- 验证策略在实时环境的表现
- 测试订单执行逻辑
- 积累实盘经验

#### 实施方案
```python
"""模拟盘执行脚本"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from datetime import datetime
from portfolio.manager import PortfolioManager
from scoring.factory import ScorerFactory
from config import get_config
import json

def run_paper_trading():
    """模拟盘执行"""
    config = get_config()
    scorer = ScorerFactory.create(config)
    portfolio = PortfolioManager(capital=200000)

    # 生成今日信号
    today = datetime.now().strftime("%Y-%m-%d")
    signals = scorer.generate_signals(today)

    # 记录信号
    log_file = Path("logs/paper_trading.jsonl")
    log_file.parent.mkdir(exist_ok=True)

    with open(log_file, "a") as f:
        f.write(json.dumps({
            "date": today,
            "signals": signals.to_dict('records'),
            "portfolio": portfolio.get_positions()
        }, ensure_ascii=False) + "\n")

    print(f"模拟盘信号已生成: {len(signals)}个")
    print(signals[['code', 'name', 'score', 'action']].to_string())

if __name__ == "__main__":
    run_paper_trading()
```

#### 每日流程
1. 17:30 数据更新完成
2. 17:35 运行 `run_paper_trading()` 生成信号
3. 手动记录实际市场价格
4. 周末分析模拟盘vs实际偏差

### 2.2 小资金实盘（2-3个月）

#### 资金配置
- 初始资金: ¥20,000（总资金的10%）
- 单股上限: ¥4,000（20%）
- 目标持仓: 3-5只

#### 风险控制
- 单日最大亏损: -3%（触发暂停交易）
- 单周最大亏损: -5%（触发策略审查）
- 单月最大亏损: -10%（触发策略暂停）

#### 执行纪律
```python
"""实盘风控检查"""
def check_risk_limits(portfolio, config):
    """检查风控限制"""
    daily_loss = portfolio.get_daily_pnl_pct()
    weekly_loss = portfolio.get_weekly_pnl_pct()
    monthly_loss = portfolio.get_monthly_pnl_pct()

    alerts = []
    if daily_loss < -0.03:
        alerts.append("⚠️ 单日亏损超3%，暂停交易")
    if weekly_loss < -0.05:
        alerts.append("⚠️ 单周亏损超5%，审查策略")
    if monthly_loss < -0.10:
        alerts.append("🛑 单月亏损超10%，暂停策略")

    return alerts
```

### 2.3 实盘监控指标

#### 关键指标
- **执行偏差**: 信号价格 vs 实际成交价
- **滑点成本**: 实际滑点 vs 回测假设（0.2%）
- **信号有效性**: 买入后N日收益分布
- **策略衰减**: 实盘Sharpe vs 回测Sharpe

#### 监控脚本
```python
"""实盘表现监控"""
def analyze_live_performance():
    """分析实盘表现"""
    import pandas as pd

    # 读取交易记录
    trades = pd.read_json("logs/live_trades.jsonl", lines=True)

    # 计算执行偏差
    trades['slippage'] = (trades['actual_price'] - trades['signal_price']) / trades['signal_price']
    avg_slippage = trades['slippage'].mean()

    # 计算信号有效性
    trades['forward_return_5d'] = trades['price_5d_later'] / trades['actual_price'] - 1
    win_rate = (trades['forward_return_5d'] > 0).mean()

    print(f"平均滑点: {avg_slippage:.2%}")
    print(f"5日胜率: {win_rate:.2%}")
    print(f"5日平均收益: {trades['forward_return_5d'].mean():.2%}")
```

### 2.4 实盘日志格式

```json
{
  "date": "2026-03-07",
  "action": "buy",
  "code": "600519",
  "name": "贵州茅台",
  "signal_price": 1650.00,
  "actual_price": 1653.50,
  "shares": 100,
  "amount": 165350,
  "slippage_pct": 0.21,
  "reason": "score=8.5, 技术面强势+基本面优秀"
}
```

## 三、实施时间表

| 阶段 | 时间 | 任务 | 验收标准 |
|------|------|------|----------|
| 准备期 | Week 1 | 安装定时任务，测试数据更新 | 数据自动更新正常 |
| 模拟盘 | Week 2-9 | 每日生成信号，记录偏差 | 积累60个交易日数据 |
| 分析期 | Week 10 | 分析模拟盘表现，调整参数 | 实盘Sharpe > 1.0 |
| 小资金实盘 | Week 11-22 | ¥20k实盘验证 | 收益率 > 15% |
| 扩大规模 | Week 23+ | 逐步增加至¥200k | 持续盈利 |

## 四、快速启动命令

```bash
# 1. 安装定时任务
bash scheduler_update.sh install

# 2. 手动触发更新
bash scheduler_update.sh daily    # 日线增量更新
bash scheduler_update.sh weekly   # 基本面全量更新
bash scheduler_update.sh monthly  # 模型重训练

# 3. 检查数据质量
python monitor_data_quality.py

# 4. 运行模拟盘
python run_paper_trading.py

# 5. 查看定时任务状态
bash scheduler_update.sh status
```
