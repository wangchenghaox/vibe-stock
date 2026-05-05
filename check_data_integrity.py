#!/usr/bin/env python3
"""
股票数据完整性检查脚本

检查内容：
1. Parquet 日线数据文件数量和完整性
2. SQLite 数据库表结构和记录数
3. 数据时间范围覆盖情况
4. 异常文件检测

用法:
    python check_data_integrity.py
    python check_data_integrity.py --verbose  # 显示详细信息
    python check_data_integrity.py --sample 10  # 抽样检查10个文件
"""

import sys
import sqlite3
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter
from typing import Optional

import pandas as pd
import numpy as np

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.cache import CacheManager


class DataIntegrityChecker:
    """股票数据完整性检查器"""
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.cache = CacheManager()
        self.db_path = PROJECT_ROOT / "data" / "db" / "stocks.db"
        self.parquet_dir = PROJECT_ROOT / "data" / "db" / "parquet"
        self.issues = []
        self.warnings = []
        
    def log(self, msg: str, level: str = "info"):
        """输出日志"""
        prefix = {"info": "ℹ️", "ok": "✅", "warn": "⚠️", "error": "❌", "title": "🔍"}.get(level, "•")
        print(f"{prefix} {msg}")
        
    def check_all(self) -> dict:
        """执行所有检查"""
        results = {
            "timestamp": datetime.now().isoformat(),
            "checks": {}
        }
        
        print("=" * 60)
        print("📊 股票数据完整性检查报告")
        print("=" * 60)
        
        # 1. 检查目录结构
        self._check_directory_structure()
        
        # 2. 检查 Parquet 文件
        parquet_stats = self._check_parquet_files()
        results["checks"]["parquet"] = parquet_stats
        
        # 3. 检查 SQLite 数据库
        sqlite_stats = self._check_sqlite_database()
        results["checks"]["sqlite"] = sqlite_stats
        
        # 4. 检查数据一致性
        consistency_stats = self._check_data_consistency()
        results["checks"]["consistency"] = consistency_stats
        
        # 5. 样本数据质量检查
        sample_stats = self._check_sample_quality()
        results["checks"]["sample_quality"] = sample_stats
        
        # 6. 输出汇总
        self._print_summary(results)
        
        return results
    
    def _check_directory_structure(self):
        """检查目录结构"""
        self.log("检查目录结构", "title")
        
        required_dirs = [
            PROJECT_ROOT / "data" / "db",
            PROJECT_ROOT / "data" / "db" / "parquet",
        ]
        
        for dir_path in required_dirs:
            if dir_path.exists():
                self.log(f"目录存在: {dir_path.relative_to(PROJECT_ROOT)}", "ok")
            else:
                self.log(f"目录缺失: {dir_path.relative_to(PROJECT_ROOT)}", "error")
                self.issues.append(f"Missing directory: {dir_path}")
    
    def _check_parquet_files(self) -> dict:
        """检查 Parquet 日线数据文件"""
        self.log("\n📁 检查 Parquet 日线数据文件", "title")
        
        stats = {
            "total_files": 0,
            "valid_files": 0,
            "corrupt_files": 0,
            "empty_files": 0,
            "total_records": 0,
            "file_sizes": [],
            "date_ranges": []
        }
        
        if not self.parquet_dir.exists():
            self.log(f"Parquet 目录不存在: {self.parquet_dir}", "error")
            return stats
        
        # 获取所有 parquet 文件
        parquet_files = list(self.parquet_dir.glob("*.parquet"))
        stats["total_files"] = len(parquet_files)
        
        self.log(f"发现 {len(parquet_files)} 个 Parquet 文件")
        
        # 检查每个文件
        for i, file_path in enumerate(parquet_files):
            if self.verbose and i % 500 == 0:
                print(f"  进度: {i}/{len(parquet_files)} files...")
            
            file_size = file_path.stat().st_size
            stats["file_sizes"].append(file_size)
            
            # 检查空文件
            if file_size == 0:
                stats["empty_files"] += 1
                self.warnings.append(f"Empty file: {file_path.name}")
                continue
            
            # 尝试读取文件
            try:
                df = pd.read_parquet(file_path)
                
                if len(df) == 0:
                    stats["empty_files"] += 1
                    self.warnings.append(f"Empty dataframe: {file_path.name}")
                    continue
                
                stats["valid_files"] += 1
                stats["total_records"] += len(df)
                
                # 检查必需的列
                required_cols = ["trade_date", "open", "high", "low", "close", "volume"]
                missing_cols = [c for c in required_cols if c not in df.columns]
                
                if missing_cols:
                    self.warnings.append(f"{file_path.name}: missing columns {missing_cols}")
                
                # 记录日期范围
                if "trade_date" in df.columns:
                    date_range = {
                        "code": file_path.stem,
                        "min_date": df["trade_date"].min(),
                        "max_date": df["trade_date"].max(),
                        "days": len(df)
                    }
                    stats["date_ranges"].append(date_range)
                    
            except Exception as e:
                stats["corrupt_files"] += 1
                self.issues.append(f"Corrupt file {file_path.name}: {e}")
        
        # 输出统计
        self.log(f"有效文件: {stats['valid_files']}", "ok")
        self.log(f"损坏文件: {stats['corrupt_files']}", "warn" if stats["corrupt_files"] > 0 else "ok")
        self.log(f"空文件: {stats['empty_files']}", "warn" if stats["empty_files"] > 0 else "ok")
        self.log(f"总记录数: {stats['total_records']:,}")
        
        if stats["file_sizes"]:
            sizes = stats["file_sizes"]
            self.log(f"文件大小: 平均 {np.mean(sizes)/1024:.1f} KB, "
                    f"最小 {min(sizes)/1024:.1f} KB, 最大 {max(sizes)/1024:.1f} KB")
        
        # 日期范围统计
        if stats["date_ranges"]:
            all_min_dates = [d["min_date"] for d in stats["date_ranges"]]
            all_max_dates = [d["max_date"] for d in stats["date_ranges"]]
            all_days = [d["days"] for d in stats["date_ranges"]]
            
            self.log(f"\n📅 日期覆盖统计:")
            self.log(f"  最早数据: {min(all_min_dates)}")
            self.log(f"  最新数据: {max(all_max_dates)}")
            self.log(f"  平均每个股票 {np.mean(all_days):.0f} 天数据")
            self.log(f"  最少天数: {min(all_days)} 天")
            self.log(f"  最多天数: {max(all_days)} 天")
        
        return stats
    
    def _check_sqlite_database(self) -> dict:
        """检查 SQLite 数据库"""
        self.log("\n🗄️ 检查 SQLite 数据库", "title")
        
        stats = {
            "db_exists": False,
            "db_size_mb": 0,
            "tables": {}
        }
        
        if not self.db_path.exists():
            self.log(f"数据库文件不存在: {self.db_path}", "error")
            return stats
        
        stats["db_exists"] = True
        stats["db_size_mb"] = self.db_path.stat().st_size / (1024 * 1024)
        
        self.log(f"数据库大小: {stats['db_size_mb']:.2f} MB", "ok")
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # 获取所有表
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]
            
            self.log(f"发现 {len(tables)} 个表: {', '.join(tables)}")
            
            # 检查每个表的记录数
            for table in tables:
                try:
                    cursor.execute(f"SELECT COUNT(*) FROM {table}")
                    count = cursor.fetchone()[0]
                    
                    # 获取列信息
                    cursor.execute(f"PRAGMA table_info({table})")
                    columns = [row[1] for row in cursor.fetchall()]
                    
                    stats["tables"][table] = {
                        "count": count,
                        "columns": columns
                    }
                    
                    self.log(f"  {table}: {count:,} 条记录, {len(columns)} 个字段")
                    
                    # 特殊检查：fundamental 表的 pe_ttm 和 pb
                    if table == "fundamental":
                        cursor.execute("SELECT COUNT(*) FROM fundamental WHERE pe_ttm IS NOT NULL AND pe_ttm != 0")
                        pe_count = cursor.fetchone()[0]
                        cursor.execute("SELECT COUNT(*) FROM fundamental WHERE pb IS NOT NULL AND pb != 0")
                        pb_count = cursor.fetchone()[0]
                        
                        self.log(f"    - 有效 PE 数据: {pe_count} 条", "ok" if pe_count > 0 else "warn")
                        self.log(f"    - 有效 PB 数据: {pb_count} 条", "ok" if pb_count > 0 else "warn")
                        
                        if pe_count == 0:
                            self.warnings.append("fundamental 表中无有效 PE 数据")
                    
                    # 检查 market_sentiment 表
                    if table == "market_sentiment":
                        cursor.execute("SELECT MIN(trade_date), MAX(trade_date) FROM market_sentiment")
                        result = cursor.fetchone()
                        if result and result[0]:
                            self.log(f"    - 日期范围: {result[0]} ~ {result[1]}")
                    
                    # 检查 stock_list
                    if table == "stock_list":
                        cursor.execute("SELECT COUNT(DISTINCT market) FROM stock_list")
                        markets = cursor.fetchone()[0]
                        self.log(f"    - 覆盖 {markets} 个市场")
                        
                except Exception as e:
                    self.log(f"  {table}: 查询失败 - {e}", "error")
                    stats["tables"][table] = {"error": str(e)}
            
            conn.close()
            
        except Exception as e:
            self.log(f"数据库检查失败: {e}", "error")
            stats["error"] = str(e)
        
        return stats
    
    def _check_data_consistency(self) -> dict:
        """检查数据一致性"""
        self.log("\n🔄 检查数据一致性", "title")
        
        stats = {
            "orphaned_parquet": [],  # 有 parquet 但无 stock_list 记录
            "missing_parquet": [],   # 有 stock_list 但无 parquet
            "date_gaps": []
        }
        
        try:
            # 获取 stock_list 中的代码
            conn = sqlite3.connect(self.db_path)
            stock_list_df = pd.read_sql("SELECT code, name FROM stock_list", conn)
            conn.close()
            
            stock_codes = set(stock_list_df["code"].tolist())
            parquet_codes = set(p.stem for p in self.parquet_dir.glob("*.parquet"))
            
            # 检查差异
            orphaned = parquet_codes - stock_codes
            missing = stock_codes - parquet_codes
            
            stats["orphaned_parquet"] = list(orphaned)
            stats["missing_parquet"] = list(missing)
            
            self.log(f"stock_list 记录: {len(stock_codes)} 只")
            self.log(f"parquet 文件: {len(parquet_codes)} 只")
            
            if orphaned:
                self.log(f"孤儿 parquet 文件 (有数据但无列表): {len(orphaned)} 个", "warn")
                if self.verbose and len(orphaned) <= 10:
                    for code in sorted(orphaned)[:10]:
                        self.log(f"  - {code}")
            else:
                self.log("无孤儿 parquet 文件", "ok")
            
            if missing:
                self.log(f"缺失 parquet 文件 (有列表但无数据): {len(missing)} 个", "warn")
                if self.verbose and len(missing) <= 10:
                    for code in sorted(missing)[:10]:
                        name = stock_list_df[stock_list_df["code"] == code]["name"].values
                        name = name[0] if len(name) > 0 else "Unknown"
                        self.log(f"  - {code} ({name})")
            else:
                self.log("无缺失 parquet 文件", "ok")
            
            # 检查日期连续性（抽样）
            self.log(f"\n📅 检查日期连续性 (抽样)...")
            sample_codes = list(parquet_codes)[:20]
            
            for code in sample_codes:
                try:
                    df = pd.read_parquet(self.parquet_dir / f"{code}.parquet")
                    if "trade_date" not in df.columns or len(df) < 2:
                        continue
                    
                    df = df.sort_values("trade_date")
                    df["date"] = pd.to_datetime(df["trade_date"])
                    df["prev_date"] = df["date"].shift(1)
                    df["gap"] = (df["date"] - df["prev_date"]).dt.days
                    
                    # 找出大于5天的间隔（可能是长假，但超过10天可能是数据缺失）
                    gaps = df[df["gap"] > 10]
                    if len(gaps) > 0:
                        stats["date_gaps"].append({
                            "code": code,
                            "gaps": len(gaps)
                        })
                except:
                    pass
            
            if stats["date_gaps"]:
                self.log(f"发现 {len(stats['date_gaps'])} 个文件有大间隔 (>10天)", "warn")
            else:
                self.log("抽样的文件日期连续性良好", "ok")
                
        except Exception as e:
            self.log(f"一致性检查失败: {e}", "error")
        
        return stats
    
    def _check_sample_quality(self) -> dict:
        """抽样检查数据质量"""
        self.log("\n🔬 抽样数据质量检查", "title")
        
        stats = {
            "samples_checked": 0,
            "price_anomalies": 0,
            "volume_anomalies": 0,
            "ohlc_violations": 0
        }
        
        # 随机抽样检查
        parquet_files = list(self.parquet_dir.glob("*.parquet"))
        if len(parquet_files) < 5:
            self.log("文件数量太少，跳过抽样检查", "warn")
            return stats
        
        import random
        sample_files = random.sample(parquet_files, min(20, len(parquet_files)))
        
        for file_path in sample_files:
            try:
                df = pd.read_parquet(file_path)
                stats["samples_checked"] += 1
                
                # 检查 OHLC 逻辑错误 (high < low, close > high 等)
                if all(c in df.columns for c in ["open", "high", "low", "close"]):
                    violations = df[
                        (df["high"] < df["low"]) |
                        (df["close"] > df["high"]) |
                        (df["close"] < df["low"]) |
                        (df["open"] > df["high"]) |
                        (df["open"] < df["low"])
                    ]
                    if len(violations) > 0:
                        stats["ohlc_violations"] += 1
                        self.warnings.append(f"{file_path.stem}: {len(violations)} OHLC violations")
                
                # 检查异常价格 (涨停/跌停超过 20% 可能是错误)
                if "pct_change" in df.columns:
                    extreme_moves = df[df["pct_change"].abs() > 20]
                    if len(extreme_moves) > 0:
                        stats["price_anomalies"] += len(extreme_moves)
                
                # 检查成交量为 0 但价格变动的情况
                if "volume" in df.columns and "pct_change" in df.columns:
                    zero_vol_moves = df[(df["volume"] == 0) & (df["pct_change"].abs() > 0.1)]
                    if len(zero_vol_moves) > 0:
                        stats["volume_anomalies"] += len(zero_vol_moves)
                        
            except Exception as e:
                pass
        
        self.log(f"抽样检查了 {stats['samples_checked']} 个文件")
        self.log(f"OHLC 逻辑错误: {stats['ohlc_violations']} 个文件", 
                "warn" if stats["ohlc_violations"] > 0 else "ok")
        self.log(f"极端价格变动 (>20%): {stats['price_anomalies']} 条",
                "warn" if stats["price_anomalies"] > 10 else "ok")
        self.log(f"零成交量但有价格变动: {stats['volume_anomalies']} 条",
                "warn" if stats["volume_anomalies"] > 0 else "ok")
        
        return stats
    
    def _print_summary(self, results: dict):
        """输出汇总报告"""
        print("\n" + "=" * 60)
        print("📋 检查汇总")
        print("=" * 60)
        
        # 严重问题
        if self.issues:
            print(f"\n❌ 发现 {len(self.issues)} 个严重问题:")
            for issue in self.issues[:10]:
                print(f"   - {issue}")
            if len(self.issues) > 10:
                print(f"   ... 还有 {len(self.issues) - 10} 个问题")
        else:
            print("\n✅ 未发现严重问题")
        
        # 警告
        if self.warnings:
            print(f"\n⚠️  发现 {len(self.warnings)} 个警告:")
            for warning in self.warnings[:10]:
                print(f"   - {warning}")
            if len(self.warnings) > 10:
                print(f"   ... 还有 {len(self.warnings) - 10} 个警告")
        else:
            print("\n✅ 无警告")
        
        # 数据覆盖情况
        parquet_stats = results["checks"].get("parquet", {})
        sqlite_stats = results["checks"].get("sqlite", {})
        
        print(f"\n📊 数据覆盖:")
        print(f"   - Parquet 文件: {parquet_stats.get('total_files', 0)} 个")
        print(f"   - 有效文件: {parquet_stats.get('valid_files', 0)} 个")
        print(f"   - 总记录数: {parquet_stats.get('total_records', 0):,} 条")
        
        if "tables" in sqlite_stats:
            for table, info in sqlite_stats["tables"].items():
                if "count" in info:
                    print(f"   - {table} 表: {info['count']:,} 条记录")
        
        # 整体健康度评分
        score = 100
        score -= len(self.issues) * 10
        score -= len(self.warnings) * 2
        score -= parquet_stats.get('corrupt_files', 0) * 5
        score -= parquet_stats.get('empty_files', 0) * 2
        score = max(0, score)
        
        print(f"\n💯 数据健康度评分: {score}/100")
        
        if score >= 90:
            print("   🟢 优秀 - 数据质量良好")
        elif score >= 70:
            print("   🟡 良好 - 有少量问题需要关注")
        elif score >= 50:
            print("   🟠 一般 - 建议修复发现的问题")
        else:
            print("   🔴 较差 - 需要立即修复")
        
        print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(description="股票数据完整性检查工具")
    parser.add_argument("--verbose", "-v", action="store_true", 
                       help="显示详细信息")
    parser.add_argument("--sample", "-s", type=int, default=20,
                       help="抽样检查的文件数量 (默认: 20)")
    parser.add_argument("--output", "-o", type=str, default=None,
                       help="输出 JSON 报告到文件")
    
    args = parser.parse_args()
    
    checker = DataIntegrityChecker(verbose=args.verbose)
    results = checker.check_all()
    
    if args.output:
        import json
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n📄 详细报告已保存到: {args.output}")


if __name__ == "__main__":
    main()
