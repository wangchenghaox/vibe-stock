"""清理损坏的Parquet文件"""
import pandas as pd
from pathlib import Path
from tqdm import tqdm

parquet_dir = Path("data/db/parquet")
files = list(parquet_dir.glob("*.parquet"))

corrupted = []
for f in tqdm(files, desc="Checking"):
    try:
        df = pd.read_parquet(f)
        if len(df) == 0:
            corrupted.append(f)
    except Exception:
        corrupted.append(f)

print(f"\n损坏文件: {len(corrupted)}/{len(files)}")
if corrupted:
    for f in corrupted[:10]:
        print(f"  {f.name}")

    confirm = input(f"\n删除{len(corrupted)}个损坏文件? (y/n): ")
    if confirm.lower() == 'y':
        for f in corrupted:
            f.unlink()
        print("已删除")
