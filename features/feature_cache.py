"""
特征缓存管理器 — 按类别隔离的精细化缓存

核心能力：
1. 每个特征类别（technical/fundamental/market）独立版本号
2. 配置变化时只清空受影响的类别
3. 数据源变化时自动检测（SQLite 指纹）
4. 按日期存储 Parquet，Zstd 压缩

使用方式：
    from features.feature_cache import FeatureCache

    cache = FeatureCache()
    # 加载
    df = cache.load("2023-03-06", codes=["600519", ...], category="technical")
    # 保存
    cache.save("2023-03-06", "technical", df)
    # 清空指定类别
    cache.clear_category("technical")
"""
import hashlib
import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from config import get_config

logger = logging.getLogger(__name__)


def _hash_dict(d: dict) -> str:
    """递归字典哈希，生成 8 位十六进制版本号"""
    return hashlib.md5(str(d).encode("utf-8")).hexdigest()[:8]


class FeatureCache:
    """特征缓存管理器（类别级隔离）"""

    def __init__(self, base_dir: str = "data/features"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self.cfg = get_config()
        self.db_path = Path(self.cfg["data"]["db_path"])

        # 计算当前各类别的版本号
        self.versions = self._compute_versions()

        # 检查并清空版本变化的类别
        self._check_and_clear()

    # ------------------------------------------------------------------
    # 版本号管理
    # ------------------------------------------------------------------

    def _compute_versions(self) -> dict[str, str]:
        """为每个特征类别计算独立的版本哈希"""
        versions = {}
        cfg = self.cfg

        # technical 版本号：基于 technical 参数
        versions["technical"] = _hash_dict(cfg.get("technical", {}))

        # fundamental 版本号：基于评分逻辑 + 数据源指纹
        versions["fundamental"] = _hash_dict({
            "indicators": (
                cfg.get("scoring", {})
                .get("rule_dimensions", {})
                .get("fundamental", {})
                .get("indicators", {})
            ),
            "data_fingerprint": self._get_fundamental_fingerprint(),
        })

        # market 版本号：基于 market_sentiment 数据源指纹
        versions["market"] = _hash_dict({
            "data_fingerprint": self._get_market_sentiment_fingerprint(),
        })

        return versions

    def _get_fundamental_fingerprint(self) -> str:
        """获取 fundamental 表的数据源指纹（行数+最新日期）"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*), MAX(report_date) FROM fundamental")
                row_count, max_date = cursor.fetchone()
                return f"{row_count}_{max_date}"
        except Exception as e:
            logger.warning(f"Failed to get fundamental fingerprint: {e}")
            return "unknown"

    def _get_market_sentiment_fingerprint(self) -> str:
        """获取 market_sentiment 表的数据源指纹"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*), MAX(trade_date) FROM market_sentiment")
                row_count, max_date = cursor.fetchone()
                return f"{row_count}_{max_date}"
        except Exception as e:
            logger.warning(f"Failed to get market_sentiment fingerprint: {e}")
            return "unknown"

    # ------------------------------------------------------------------
    # 元数据管理
    # ------------------------------------------------------------------

    def _cat_meta_path(self, category: str) -> Path:
        return self.base_dir / category / "_meta.json"

    def _load_cat_meta(self, category: str) -> dict:
        path = self._cat_meta_path(category)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"Failed to load meta for '{category}': {e}")
            return {}

    def _save_cat_meta(self, category: str, meta: dict):
        path = self._cat_meta_path(category)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def _check_and_clear(self):
        """检查各类别版本号，只清空版本变化的类别"""
        for cat, version in self.versions.items():
            meta = self._load_cat_meta(cat)
            stored_version = meta.get("version")
            if stored_version != version:
                if stored_version:
                    logger.info(
                        f"Cache version changed for '{cat}': "
                        f"{stored_version} → {version}, clearing cache"
                    )
                else:
                    logger.info(f"No existing cache for '{cat}', version: {version}")
                self._clear_category(cat)
                # 写入新版本号
                self._save_cat_meta(cat, {
                    "version": version,
                    "created_at": datetime.now().isoformat(),
                    "columns": [],
                })

    # ------------------------------------------------------------------
    # 存储操作
    # ------------------------------------------------------------------

    def _cat_dir(self, category: str) -> Path:
        return self.base_dir / category

    def _date_path(self, category: str, trade_date: str) -> Path:
        return self._cat_dir(category) / f"{trade_date}.parquet"

    def save(self, trade_date: str, category: str, df: pd.DataFrame):
        """保存指定类别和日期的特征"""
        if df is None or len(df) == 0:
            return
        path = self._date_path(category, trade_date)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, compression="zstd")

        # 更新元数据
        meta = self._load_cat_meta(category)
        meta["columns"] = sorted(set(meta.get("columns", []) + df.columns.tolist()))
        meta["last_update"] = datetime.now().isoformat()
        meta["last_trade_date"] = trade_date
        meta["row_count"] = len(df)
        self._save_cat_meta(category, meta)

        logger.debug(f"Saved cache '{category}' for {trade_date}: {len(df)} stocks, {len(df.columns)} cols")

    def load(
        self,
        trade_date: str,
        codes: list[str],
        category: str,
        min_coverage: float = 0.90,
    ) -> tuple[Optional[pd.DataFrame], list[str]]:
        """
        加载指定日期和类别的特征。

        支持部分命中：如果缓存覆盖率 ≥ min_coverage，返回缓存中的数据
        和缺失的代码列表；否则返回 (None, 全部 codes)。

        Returns:
            (cached_df, missing_codes): cached_df 为 None 时表示完全未命中
        """
        path = self._date_path(category, trade_date)
        if not path.exists():
            return None, codes

        try:
            df = pd.read_parquet(path)
        except Exception as e:
            logger.warning(f"Failed to read cache '{category}' for {trade_date}: {e}")
            return None, codes

        # 检查版本兼容性
        meta = self._load_cat_meta(category)
        if meta.get("version") != self.versions.get(category):
            logger.debug(
                f"Cache version mismatch for '{category}': "
                f"expected {self.versions.get(category)}, got {meta.get('version')}"
            )
            return None, codes

        cached_codes = [c for c in codes if c in df.index]
        coverage = len(cached_codes) / len(codes) if codes else 1.0

        if coverage < min_coverage:
            logger.debug(
                f"Cache '{category}' for {trade_date} coverage {coverage:.1%} "
                f"< {min_coverage:.0%}, will recompute all"
            )
            return None, codes

        missing = [c for c in codes if c not in df.index]
        if missing:
            logger.info(
                f"Cache '{category}' for {trade_date} partial hit: "
                f"{len(cached_codes)}/{len(codes)} ({coverage:.1%}), "
                f"recomputing {len(missing)} missing"
            )
        return df.loc[cached_codes], missing

    def exists(self, trade_date: str, category: str) -> bool:
        """检查指定日期和类别的缓存是否存在"""
        return self._date_path(category, trade_date).exists()

    def exists_all(self, trade_date: str, categories: list[str]) -> bool:
        """检查指定日期的所有类别缓存是否都存在"""
        return all(self.exists(trade_date, cat) for cat in categories)

    # ------------------------------------------------------------------
    # 清理操作
    # ------------------------------------------------------------------

    def _clear_category(self, category: str):
        """清空指定类别的所有缓存文件"""
        cat_dir = self._cat_dir(category)
        if not cat_dir.exists():
            return
        for f in cat_dir.glob("*.parquet"):
            f.unlink()
        logger.info(f"Cleared cache for category '{category}'")

    def clear_category(self, category: str):
        """外部接口：清空指定类别并更新元数据"""
        self._clear_category(category)
        meta = self._load_cat_meta(category)
        meta["cleared_at"] = datetime.now().isoformat()
        self._save_cat_meta(category, meta)

    def clear_all(self):
        """清空所有类别的缓存"""
        for cat in self.versions.keys():
            self.clear_category(cat)
        logger.info("All feature caches cleared")

    # ------------------------------------------------------------------
    # 统计信息
    # ------------------------------------------------------------------

    def stats(self, categories: Optional[list[str]] = None) -> dict[str, dict]:
        """返回各类别的缓存统计信息"""
        cats = categories or list(self.versions.keys())
        result = {}
        for cat in cats:
            cat_dir = self._cat_dir(cat)
            files = list(cat_dir.glob("*.parquet")) if cat_dir.exists() else []
            meta = self._load_cat_meta(cat)
            total_size = sum(f.stat().st_size for f in files)
            result[cat] = {
                "version": self.versions.get(cat, "unknown"),
                "stored_version": meta.get("version", "none"),
                "file_count": len(files),
                "total_size_mb": round(total_size / (1024 * 1024), 2),
                "columns": meta.get("columns", []),
                "last_update": meta.get("last_update"),
            }
        return result
