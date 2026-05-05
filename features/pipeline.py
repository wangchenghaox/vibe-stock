"""
特征流水线 — 统一调用入口

将技术、基本面、市场情绪特征合并为一个标准 DataFrame，
供评分层直接使用。

使用注册表模式 + 特征缓存：
- 新增特征类别只需注册，无需修改本文件
- 特征计算结果自动缓存到磁盘，下次直接加载
- 配置变化时只清空受影响的类别
"""
import logging
from typing import Optional

import pandas as pd

from config import get_config
from data.cache import CacheManager
from features.registry import get_registry
from features.feature_cache import FeatureCache
from features.technical import compute_technical_features
from features.fundamental import compute_fundamental_features
from features.market import compute_market_features
from features.defensive import compute_defensive_features

logger = logging.getLogger(__name__)

# 注册内置特征类别
_registry = get_registry()
_registry.register("technical", compute_technical_features)
_registry.register("fundamental", compute_fundamental_features)
_registry.register("market", compute_market_features)
_registry.register("defensive", compute_defensive_features)


def build_feature_matrix(
    codes: list[str],
    cache: CacheManager,
    as_of_date: Optional[str] = None,
) -> tuple[pd.DataFrame, dict]:
    """
    构建特征矩阵。

    从配置读取启用的特征类别，优先从缓存加载，缺失时计算并保存。
    新增特征类别时，只需在 config.yaml 的 features.categories 中添加，
    并在对应模块中调用 registry.register() 注册计算函数。

    返回:
        stock_features: DataFrame, index=code, columns=所有特征
        market_features: dict，市场整体情绪特征（所有股票共享）
    """
    cfg = get_config()
    categories = cfg.get("features", {}).get("categories", ["technical", "fundamental", "market"])

    logger.info(f"Building feature matrix for {len(codes)} stocks, date={as_of_date}")
    logger.info(f"Enabled feature categories: {categories}")

    feature_cache = FeatureCache()

    # 尝试从缓存加载（支持部分命中）
    cached = {}          # category -> DataFrame
    missing_codes = {}   # category -> list of codes to compute
    if as_of_date:
        for cat in categories:
            if cat == "market":
                continue  # market 不缓存
            df, miss = feature_cache.load(as_of_date, codes, cat)
            if df is not None:
                cached[cat] = df
                missing_codes[cat] = miss
                if miss:
                    logger.info(
                        f"Feature '{cat}': partial cache ({len(df)} stocks), "
                        f"recomputing {len(miss)} missing"
                    )
                else:
                    logger.info(
                        f"Feature '{cat}': loaded from cache "
                        f"({len(df)} stocks, {len(df.columns)} cols)"
                    )

    # 计算缺失的类别或缺失的代码
    stock_dfs = []
    market_features = {}
    registry = get_registry()

    for cat in categories:
        if cat == "market":
            # market 类别签名特殊：(cache, as_of_date)，不需要 codes
            logger.info(f"Feature '{cat}': computing...")
            try:
                result = registry._registry[cat](cache, as_of_date)
                if isinstance(result, dict):
                    market_features = result
                    score = result.get("market_sentiment_score", 0)
                    logger.info(f"Feature '{cat}': market_sentiment_score={score:.2f}")
            except Exception as e:
                logger.error(f"Failed to compute feature category '{cat}': {e}")
            continue

        if cat in cached and not missing_codes.get(cat):
            # 完全缓存命中
            stock_dfs.append(cached[cat])
            continue

        # 需要计算：全部（未命中）或部分（部分命中）
        codes_to_compute = missing_codes.get(cat, codes)
        logger.info(
            f"Feature '{cat}': computing {len(codes_to_compute)} stocks..."
        )
        try:
            result = registry.compute(cat, codes_to_compute, cache, as_of_date)

            if isinstance(result, pd.DataFrame) and len(result) > 0:
                logger.info(f"Feature '{cat}': computed {len(result)} stocks")

                # 合并缓存 + 新计算
                if cat in cached:
                    combined = pd.concat([cached[cat], result])
                    # 去重（新计算的覆盖旧的）
                    combined = combined[~combined.index.duplicated(keep="last")]
                    result = combined
                    logger.info(
                        f"Feature '{cat}': merged cache+compute = {len(result)} stocks"
                    )

                stock_dfs.append(result)
                # 保存到缓存
                if as_of_date:
                    feature_cache.save(as_of_date, cat, result)
            else:
                # 新计算为空，但如果有缓存数据则回退使用缓存
                if cat in cached:
                    logger.warning(
                        f"Feature '{cat}' recomputed empty, falling back to "
                        f"cached {len(cached[cat])} stocks"
                    )
                    stock_dfs.append(cached[cat])
                else:
                    logger.warning(f"Feature '{cat}' returned empty or unexpected type")
        except Exception as e:
            logger.error(f"Failed to compute feature category '{cat}': {e}")

    # 合并所有股票级别特征
    if not stock_dfs:
        return pd.DataFrame(), market_features

    stock_features = stock_dfs[0]
    for df in stock_dfs[1:]:
        stock_features = stock_features.join(df, how="outer")

    return stock_features, market_features
