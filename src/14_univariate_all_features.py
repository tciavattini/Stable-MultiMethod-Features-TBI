"""
14_univariate_all_features.py — Phenotypic characterisation without selective inference.

Usage (from src/):
    python 14_univariate_all_features.py --data ../data --out ../results/additional/univariate_all
"""
import argparse, importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

_spec = importlib.util.spec_from_file_location("nc", Path(__file__).with_name("10_nested_cv.py"))
nc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(nc)

STABLE22 = ["T0_severe_fatigue_rate", "num_neurological_symp", "Q20. Swglands", "T0_muscle_pain_rate",
            "T0_mood_rate", "Q27. Lighthead.", "Q47Anxiety", "T0_symp_today_rate", "Q35Facial",
            "Q53_antib_symp_improv", "Q42Tinnit", "num_total_symptoms", "Q40Vision", "CD8%", "Other_empl",
            "age", "CD3%", "Q12_trt_care_rate", "cardiac_symp", "Q30. Intensity",
            "Q55_alternative_trt_success", "BaB M IgG"]
MIN_SAMPLES, ALPHA, D_THR = 20, 0.05, 0.2


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q); out[o] = q
    return np.clip(out, 0, 1)


def cohens_d(a, b):
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * np.var(a, ddof=1) + (n2 - 1) * np.var(b, ddof=1)) / (n1 + n2 - 2))
    return (np.mean(a) - np.mean(b)) / sp if sp > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--continuous", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, y, feats, _ = nc.load(a.data, a.continuous)
    rows = []
    for j, f in enumerate(feats):
        xh = X[y == 1, j]; xn = X[y == 0, j]
        miss = (np.isnan(xh).sum() + np.isnan(xn).sum()) / len(y) * 100
        xh = xh[~np.isnan(xh)]; xn = xn[~np.isnan(xn)]
        if len(xh) < MIN_SAMPLES or len(xn) < MIN_SAMPLES or np.ptp(np.r_[xh, xn]) == 0:
            continue
        U, _ = mannwhitneyu(xh, xn, alternative="greater")
        _, p = mannwhitneyu(xh, xn, alternative="two-sided")
        rows.append(dict(feature=f, in_stable_set=f in STABLE22, missing_pct=miss, n_high=len(xh), n_non=len(xn),
                         mean_high=xh.mean(), mean_non=xn.mean(), cohens_d=cohens_d(xh, xn),
                         cles=U / (len(xh) * len(xn)), mwu_p=p))
    df = pd.DataFrame(rows)
    df["q_all_features"] = bh(df.mwu_p)
    st = df.in_stable_set
    df.loc[st, "q_stable_only (as in manuscript)"] = bh(df.loc[st, "mwu_p"])
    sig = lambda q: (df.cohens_d.abs() >= D_THR) & (q < ALPHA)
    df["significant_all_features"] = sig(df.q_all_features)
    df["significant_stable_only"] = sig(df["q_stable_only (as in manuscript)"].fillna(1))
    df = df.sort_values("mwu_p")
    df.to_csv(out / "univariate_all_features.csv", index=False)

    print(f"Tested {len(df)} of {len(feats)} features (>= {MIN_SAMPLES} observed values per group)")
    print(f"Significant with FDR over the 22 stable features only (manuscript): {int(df.significant_stable_only.sum())}")
    print(f"Significant with FDR over all tested features:                   {int(df.significant_all_features.sum())}")
    pd.set_option("display.width", 200)
    print(df[df.significant_all_features | df.significant_stable_only][
        ["feature", "in_stable_set", "cohens_d", "mwu_p", "q_stable_only (as in manuscript)", "q_all_features"]
    ].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
