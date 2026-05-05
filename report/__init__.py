"""报告层 __init__"""
from report.daily import generate_daily_report
from report.backtest_report import generate_backtest_report

__all__ = ["generate_daily_report", "generate_backtest_report"]
