"""
特征注册中心 — 统一管理所有特征计算函数

使用方式：
    1. 在特征模块中注册计算函数
    2. pipeline 从注册表动态调用
    3. 新增特征只需注册 + 改配置，无需修改 pipeline

示例：
    from features.registry import FeatureRegistry

    registry = FeatureRegistry()
    registry.register("technical", compute_technical_features)
    registry.register("fundamental", compute_fundamental_features)

    # 在 pipeline 中动态调用
    features = registry.compute_all(codes, cache, as_of_date)
"""
import logging
from typing import Callable, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# 特征计算函数签名：fn(codes, cache, as_of_date) -> pd.DataFrame | dict
FeatureComputeFn = Callable


class FeatureRegistry:
    """
    特征注册表（单例）。

    每个特征类别对应一个计算函数，返回 DataFrame（index=code, columns=特征名）
    或 dict（市场整体特征）。
    """

    _instance: Optional["FeatureRegistry"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._registry: dict[str, FeatureComputeFn] = {}
        return cls._instance

    def register(
        self,
        name: str,
        compute_fn: FeatureComputeFn,
        force: bool = False,
    ):
        """
        注册一个特征类别的计算函数。

        Args:
            name: 特征类别名，如 "technical", "fundamental", "market"
            compute_fn: 计算函数，签名 (codes, cache, as_of_date) -> DataFrame | dict
            force: 是否强制覆盖已存在的注册
        """
        if name in self._registry and not force:
            logger.warning(f"Feature category '{name}' already registered, skipping. Use force=True to override.")
            return
        self._registry[name] = compute_fn
        logger.debug(f"Registered feature category: {name}")

    def unregister(self, name: str):
        """注销一个特征类别"""
        if name in self._registry:
            del self._registry[name]
            logger.debug(f"Unregistered feature category: {name}")

    def list_categories(self) -> list[str]:
        """列出所有已注册的类别名"""
        return list(self._registry.keys())

    def compute(
        self,
        name: str,
        codes: list[str],
        cache,
        as_of_date: Optional[str] = None,
    ) -> pd.DataFrame | dict:
        """
        计算指定类别的特征。

        Returns:
            DataFrame (股票级别) 或 dict (市场整体)
        """
        if name not in self._registry:
            raise KeyError(
                f"Feature category '{name}' not registered. "
                f"Available: {self.list_categories()}"
            )
        fn = self._registry[name]
        try:
            return fn(codes, cache, as_of_date)
        except Exception as e:
            logger.error(f"Failed to compute feature category '{name}': {e}")
            raise

    def compute_all(
        self,
        codes: list[str],
        cache,
        as_of_date: Optional[str] = None,
        categories: Optional[list[str]] = None,
    ) -> tuple[pd.DataFrame, dict]:
        """
        批量计算所有启用的特征类别。

        Args:
            categories: 指定计算哪些类别，None 则计算所有已注册类别

        Returns:
            (stock_features: DataFrame, market_features: dict)
        """
        cats = categories or self.list_categories()
        stock_dfs = []
        market_feats = {}

        for cat in cats:
            try:
                result = self.compute(cat, codes, cache, as_of_date)
                if isinstance(result, pd.DataFrame):
                    stock_dfs.append(result)
                    logger.info(f"Feature category '{cat}': {len(result)} stocks computed")
                elif isinstance(result, dict):
                    market_feats.update(result)
                    score = result.get("market_sentiment_score", 0)
                    logger.info(f"Feature category '{cat}': market_sentiment_score={score:.2f}")
                else:
                    logger.warning(f"Feature category '{cat}' returned unexpected type: {type(result)}")
            except Exception as e:
                logger.warning(f"Skipping feature category '{cat}' due to error: {e}")
                continue

        # 合并所有股票级别特征
        if not stock_dfs:
            return pd.DataFrame(), market_feats

        stock_features = stock_dfs[0]
        for df in stock_dfs[1:]:
            stock_features = stock_features.join(df, how="outer")

        return stock_features, market_feats


# 全局单例
def get_registry() -> FeatureRegistry:
    """获取全局特征注册表实例"""
    return FeatureRegistry()
