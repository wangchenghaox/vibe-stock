#!/usr/bin/env python3
"""特征缓存管理 CLI

用法:
    python clean_feature_cache.py stats          # 查看缓存统计
    python clean_feature_cache.py clear technical # 清理 technical 缓存
    python clean_feature_cache.py clear fundamental # 清理 fundamental 缓存
    python clean_feature_cache.py clear all       # 清理全部缓存
"""
import sys

from features.feature_cache import FeatureCache


def show_stats(fc: FeatureCache):
    stats = fc.stats()
    print("\n" + "=" * 50)
    print("特征缓存统计")
    print("=" * 50)
    total_mb = 0
    for cat, stat in stats.items():
        size_mb = stat["total_size_mb"]
        total_mb += size_mb
        print(f"\n  [{cat}]")
        print(f"    版本号:  {stat['version']}")
        print(f"    文件数:  {stat['file_count']}")
        print(f"    大小:    {size_mb:.1f} MB")
        print(f"    列数:    {len(stat['columns'])}")
        print(f"    最后更新: {stat['last_update'] or 'N/A'}")
    print(f"\n  总计: {total_mb:.1f} MB")
    print("=" * 50)


def main():
    fc = FeatureCache()

    if len(sys.argv) < 2:
        show_stats(fc)
        print("\n用法:")
        print("  python clean_feature_cache.py stats")
        print("  python clean_feature_cache.py clear <category|all>")
        sys.exit(0)

    cmd = sys.argv[1]

    if cmd == "stats":
        show_stats(fc)

    elif cmd == "clear":
        if len(sys.argv) < 3:
            print("错误: 请指定类别 (technical/fundamental/market) 或 all")
            sys.exit(1)

        category = sys.argv[2]
        if category == "all":
            confirm = input("确认清理全部特征缓存? (y/n): ")
            if confirm.lower() == "y":
                fc.clear_all()
                print("已清理全部缓存")
            else:
                print("已取消")
        elif category in fc.versions:
            confirm = input(f"确认清理 '{category}' 缓存? (y/n): ")
            if confirm.lower() == "y":
                fc.clear_category(category)
                print(f"已清理 '{category}' 缓存")
            else:
                print("已取消")
        else:
            print(f"错误: 未知类别 '{category}'，可用: {list(fc.versions.keys())}")
            sys.exit(1)

    else:
        print(f"错误: 未知命令 '{cmd}'")
        print("可用命令: stats, clear")
        sys.exit(1)


if __name__ == "__main__":
    main()
