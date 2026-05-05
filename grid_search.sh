#!/bin/bash
# 止盈止损参数网格搜索（shell 版本）

cd /Users/wch/Documents/stocks
source .venv/bin/activate

START="2023-01-01"
END="2025-12-31"
CSV="reports/backtest/grid_search_results.csv"

# 写入 CSV 表头
echo "stop_loss,take_profit,trailing_stop,total_return,annualized,max_drawdown,sharpe,final_value" > "$CSV"

count=0
total=12

for sl in -0.10 -0.08 -0.06; do
  for tp in 0.12 0.15 0.20 0.25; do
    ts=0.12
    count=$((count + 1))
    echo ""
    echo "[$count/$total] stop_loss=$sl  take_profit=$tp  trailing_stop=$ts"

    # 修改 config.yaml（macOS sed 语法）
    sed -i '' "s/stop_loss_pct: .*/stop_loss_pct: $sl/" config/config.yaml
    sed -i '' "s/take_profit_pct: .*/take_profit_pct: $tp/" config/config.yaml
    sed -i '' "s/trailing_stop_pct: .*/trailing_stop_pct: $ts/" config/config.yaml

    # 运行回测并提取关键指标
    output=$(python backtest.py --start "$START" --end "$END" 2>&1)

    # 提取指标（处理中文和特殊字符）
    total_return=$(echo "$output" | grep "总收益率:" | sed 's/.*: //;s/%//;s/ //g')
    annualized=$(echo "$output" | grep "年化收益:" | sed 's/.*: //;s/%//;s/ //g')
    max_dd=$(echo "$output" | grep "最大回撤:" | sed 's/.*: //;s/%//;s/ //g')
    sharpe=$(echo "$output" | grep "Sharpe:" | sed 's/.*: //;s/ //g')
    final_value=$(echo "$output" | grep "最终价值:" | sed 's/.*: ¥//;s/,//g;s/ //g')

    # 写入 CSV
    echo "$sl,$tp,$ts,$total_return,$annualized,$max_dd,$sharpe,$final_value" >> "$CSV"

    echo "  → 收益=${total_return}%  回撤=${max_dd}%  Sharpe=${sharpe}"
  done
done

echo ""
echo "=================================================="
echo "网格搜索完成！结果保存至: $CSV"
echo "Top 5 (按收益排序):"
tail -n +2 "$CSV" | sort -t, -k4 -nr | head -5
echo "=================================================="

# 恢复默认配置
sed -i '' 's/stop_loss_pct: .*/stop_loss_pct: -0.08      # 止损线 -8%/' config/config.yaml
sed -i '' 's/take_profit_pct: .*/take_profit_pct: 0.15     # 止盈线 +15%/' config/config.yaml
sed -i '' 's/trailing_stop_pct: .*/trailing_stop_pct: 0.12   # 跟踪止损：从最高价回撤比例/' config/config.yaml
echo "默认配置已恢复"
