"""
诊断脚本：临时恢复旧版 load_fundamental 逻辑运行回测，
确认 performance drop 是否由 disclosure_date 修复引起。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from data.cache import CacheManager

# 备份并替换 load_fundamental
_original_load = CacheManager.load_fundamental

def _old_load_fundamental(self, as_of_date=None):
    import sqlite3
    with self._conn() as conn:
        if as_of_date:
            query = f"""
                SELECT * FROM fundamental
                WHERE report_date <= '{as_of_date}'
            """
        else:
            query = "SELECT * FROM fundamental"
        df = pd.read_sql(query, conn)
    if len(df) == 0:
        return df
    df = df.sort_values("report_date").groupby("code").last().reset_index()
    return df

CacheManager.load_fundamental = _old_load_fundamental

# 运行回测
from backtest.engine import BacktestEngine
from data.universe import UniverseManager
from scoring import create_scorer

cache = CacheManager()
universe = UniverseManager(cache)
scorer = create_scorer()

engine = BacktestEngine(cache, universe, scorer)
result = engine.run(start_date="2023-01-01", end_date="2025-12-31")

print("\n==================================================")
print("回测完成 (旧版 load_fundamental 逻辑)")
print(f"初始资金: ¥200,000")
print(f"最终价值: ¥{result['final_value']:,.0f}")
print(f"总收益率: {result['total_return']*100:.2f}%")
print(f"年化收益: {result['annualized_return']*100:.2f}%")
print(f"最大回撤: {result['max_drawdown']*100:.2f}%")
print(f"Sharpe:   {result['sharpe']:.3f}")
print("==================================================")

# 恢复原始方法
CacheManager.load_fundamental = _original_load
