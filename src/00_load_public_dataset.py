"""
00_load_public_dataset.py - entry point for users who start from the public dataset.

dataset/dataset.csv contains the 141 analysed patients (71 high responders, 70 non-responders)
exactly as written by 02_outcome_classification.py (df_binary_percentile.pkl): the 149 baseline
features, the T2 ratings, the derived outcome columns and the label y (1 = high, 0 = non).

This script writes that table back to
    ../results/patient_classification/df_binary_percentile.pkl
so that the pipeline can be run from step 3 (03_prepare_data.py) onwards without the
301-patient file needed by steps 1-2.

Usage (from src/):  python 00_load_public_dataset.py
"""
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
IN_CSV = SRC.parent / "dataset" / "dataset.csv"
OUT_PKL = SRC.parent / "results" / "patient_classification" / "df_binary_percentile.pkl"

df = pd.read_csv(IN_CSV, index_col=0)
counts = df["y"].value_counts().to_dict()
assert len(df) == 141 and counts.get(1) == 71 and counts.get(0) == 70, \
    f"unexpected cohort: {len(df)} rows, labels {counts}"

OUT_PKL.parent.mkdir(parents=True, exist_ok=True)
df.to_pickle(OUT_PKL)
print(f"{len(df)} patients ({counts.get(1)} high, {counts.get(0)} non), {df.shape[1]} columns")
print(f"Saved {OUT_PKL}")
