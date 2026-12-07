"""Reproduce the 40,000-row stratified subsample used for the reduced run.

Two-stage stratified sampling (651,000 -> 100,000 -> 40,000), seed 42.
Stage 1 is written to disk and read back, exactly as in the original run.

Usage:
    python make_subsample.py --raw final_dataset_with_all_features.csv --out urls_40k.csv
"""
import argparse
import os
import tempfile

import pandas as pd
from sklearn.model_selection import train_test_split

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True, help="final_dataset_with_all_features.csv from Kaggle")
ap.add_argument("--out", default="urls_40k.csv")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

df = pd.read_csv(a.raw)
_, s = train_test_split(df, test_size=100000, stratify=df["label"], random_state=a.seed)
tmp = os.path.join(tempfile.gettempdir(), "urls_100k.csv")
s.to_csv(tmp, index=False)
s = pd.read_csv(tmp)
_, t = train_test_split(s, test_size=40000, stratify=s["label"], random_state=a.seed)
t.to_csv(a.out, index=False)
print("wrote", a.out, t.shape, t["label"].value_counts().sort_index().to_dict())
