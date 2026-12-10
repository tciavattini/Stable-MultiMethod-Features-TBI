"""
12_outcome_sensitivity.py — Analyses that need the FULL cohort (301 patients), not only the
141 extreme responders: regression to the mean (Supplementary Table S17), baseline-adjusted
outcome (Supplementary Data 1 sheet D) and middle tertile (Supplementary Section S18).

Usage (from src/):
    python 12_outcome_sensitivity.py --raw ../dataset/df_ready.pkl --out ../results/additional/outcome_sensitivity
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

DOMAINS = {  # domain -> higher_is_better (same as script 02)
    "severe_fatigue_rate": False, "muscle_pain_rate": False,
    "symp_today_rate": True, "mood_rate": True}
MIN_DOMAINS = 3
RATINGS = [f"T0_{d}" for d in DOMAINS]
STABLE22 = ["T0_severe_fatigue_rate", "num_neurological_symp", "Q20. Swglands", "T0_muscle_pain_rate",
            "T0_mood_rate", "Q27. Lighthead.", "Q47Anxiety", "T0_symp_today_rate", "Q35Facial",
            "Q53_antib_symp_improv", "Q42Tinnit", "num_total_symptoms", "Q40Vision", "CD8%", "Other_empl",
            "age", "CD3%", "Q12_trt_care_rate", "cardiac_symp", "Q30. Intensity",
            "Q55_alternative_trt_success", "BaB M IgG"]
CORE5 = ["CD8%", "T0_severe_fatigue_rate", "T0_symp_today_rate", "T0_muscle_pain_rate", "T0_mood_rate"]
DERIVED_PREFIX = ("T2_", "diff_", "z_", "improve_", "class_")
DERIVED_COLS = {"y", "outcome_class", "final_class", "composite_z", "composite_improvement",
                "percentile_rank", "n_domains_available", "Unnamed: 0", "ID"}


def read_any(path):
    p = str(path)
    return pd.read_pickle(p) if p.endswith((".pkl", ".pickle")) else pd.read_csv(p, index_col=0)


def tertiles(score):
    pr = score.rank(pct=True)
    cls = pd.Series("middle", index=score.index)
    cls[pr >= 2 / 3] = "high"
    cls[pr <= 1 / 3] = "non"
    return cls


def composite(df, residualise=False):
    z = pd.DataFrame(index=df.index)
    for d, hib in DOMAINS.items():
        t0 = pd.to_numeric(df[f"T0_{d}"], errors="coerce"); t2 = pd.to_numeric(df[f"T2_{d}"], errors="coerce")
        ok = t0.notna() & t2.notna()
        if residualise:
            b, a = np.polyfit(t0[ok], t2[ok], 1)
            ch = pd.Series(np.nan, index=df.index); ch[ok] = t2[ok] - (a + b * t0[ok])
        else:
            ch = (t2 - t0).where(ok)
        zz = (ch - ch.mean()) / ch.std()
        z[d] = zz if hib else -zz
    n = z.notna().sum(axis=1)
    return z.mean(axis=1, skipna=True).where(n >= MIN_DOMAINS)


def numeric_features(df):
    feats = [c for c in df.columns if c not in DERIVED_COLS and not str(c).startswith(DERIVED_PREFIX)]
    X = df[feats].apply(pd.to_numeric, errors="coerce")
    return X.loc[:, X.notna().any()]


def fit_predict(Xtr, ytr, Xte):
    med = Xtr.median(); Xtr = Xtr.fillna(med); Xte = Xte.fillna(med)
    m, s = Xtr.mean(), Xtr.std(ddof=0).replace(0, 1)
    clf = LogisticRegression(C=1.0, max_iter=5000).fit((Xtr - m) / s, ytr)
    return clf.predict_proba((Xte - m) / s)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="df_ready.pkl (301 patients) used by script 02")
    ap.add_argument("--binary", default=None, help="dataset/dataset.csv, to check the labels match")
    ap.add_argument("--feature_names", default="../data/feature_names.csv",
                    help="restrict the residualised dataset to the modelling features (default: ../data/feature_names.csv)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    raw = read_any(a.raw)
    log = []
    say = lambda s: (print(s), log.append(s))

    # 1 ---------------------------------------------------------------- reproduce labels
    score = composite(raw)
    scored = score.dropna().index
    cls = tertiles(score[scored])
    say(f"Patients: {len(raw)}; scored (>= {MIN_DOMAINS} domains): {len(scored)}; "
        f"high/middle/non = {(cls=='high').sum()}/{(cls=='middle').sum()}/{(cls=='non').sum()}")
    if a.binary:
        b = pd.read_csv(a.binary)
        if "Unnamed: 0" in b.columns:
            b = b.set_index("Unnamed: 0")
            common = b.index.intersection(cls.index)
            agree = ((cls[common] == "high").astype(int) == b.loc[common, "y"]).mean()
            say(f"Check vs dataset.csv: {len(common)}/{len(b)} patients matched by index, label agreement {agree:.3f}")

    # 2 ---------------------------------------------------------------- regression to the mean
    rows = []
    for d in DOMAINS:
        t0 = pd.to_numeric(raw[f"T0_{d}"], errors="coerce"); t2 = pd.to_numeric(raw[f"T2_{d}"], errors="coerce")
        ok = t0.notna() & t2.notna(); t0, t2 = t0[ok], t2[ok]
        r_naive, p_naive = stats.pearsonr(t0, t2 - t0)
        r_old, p_old = stats.pearsonr((t0 + t2) / 2, t2 - t0)
        rows.append(dict(domain=d, n=int(ok.sum()), mean_T0=t0.mean(), mean_T2=t2.mean(),
                         sd_ratio_T2_T0=t2.std() / t0.std(), r_T0_T2=stats.pearsonr(t0, t2)[0],
                         r_naive_T0_change=r_naive, p_naive=p_naive,
                         r_oldham=r_old, p_oldham=p_old))
    rtm = pd.DataFrame(rows); rtm.to_csv(out / "2_regression_to_mean_oldham.csv", index=False)
    say("\nRegression to the mean (per domain):\n" + rtm.round(3).to_string(index=False))

    # 3 ---------------------------------------------------------------- residualised outcome
    rscore = composite(raw, residualise=True)
    rcls = tertiles(rscore[scored])
    ct = pd.crosstab(cls.rename("original"), rcls.rename("residualised"))
    ct.to_csv(out / "3_crosstab_original_vs_residualised.csv")
    say("\nOriginal vs residualised tertiles:\n" + ct.to_string())
    keep = rcls[rcls != "middle"].index
    X = numeric_features(raw)
    if a.feature_names and Path(a.feature_names).exists():
        names = pd.read_csv(a.feature_names)["feature_name"].astype(str).tolist()
        miss = [n for n in names if n not in X.columns]
        if miss:
            say(f"Warning: {len(miss)} modelling features not found in the raw file: {miss[:10]}")
        X = X[[n for n in names if n in X.columns]]
    res_ds = X.loc[keep].copy(); res_ds["y"] = (rcls[keep] == "high").astype(int)
    res_ds.to_csv(out / "dataset_residualised.csv")  # index saved as 'Unnamed: 0'-style first column
    say(f"Wrote dataset_residualised.csv: {len(keep)} patients x {X.shape[1]} features "
        f"(high={int(res_ds.y.sum())}, non={int((1-res_ds.y).sum())})")
    pd.DataFrame({"composite_original": score, "class_original": cls,
                  "composite_residualised": rscore, "class_residualised": rcls}).to_csv(out / "3_scores_all_patients.csv")

    # 4 ---------------------------------------------------------------- middle tertile
    X = X.loc[scored]
    ext = cls[cls != "middle"].index; mid = cls[cls == "middle"].index
    y = (cls[ext] == "high").astype(int)
    preds = {}
    for name, cols in {"stable22": [c for c in STABLE22 if c in X.columns], "ratings4": RATINGS}.items():
        p = pd.Series(np.nan, index=scored)
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=42).split(ext, y):
            p[ext[te]] = fit_predict(X.loc[ext[tr], cols], y.iloc[tr], X.loc[ext[te], cols])
        p[mid] = fit_predict(X.loc[ext, cols], y, X.loc[mid, cols])
        preds[name] = p
    # per-patient predictions, input of figS8_middle_responders.py
    pd.DataFrame({"group": cls[scored], "p_stable22": preds["stable22"], "p_ratings4": preds["ratings4"]}) \
        .to_csv(out / "per_patient_predictions.csv", index_label="patient")
    order = {"non": 0, "middle": 1, "high": 2}; g = cls.map(order)
    rows = []
    for name, p in preds.items():
        grp = [p[cls == k] for k in ("non", "middle", "high")]
        rows.append(dict(model=name, **{f"median_P_{k}": v.median() for k, v in zip(("non", "middle", "high"), grp)},
                         kruskal_p=stats.kruskal(*grp).pvalue, spearman_trend=stats.spearmanr(g, p)[0],
                         spearman_p=stats.spearmanr(g, p)[1],
                         spearman_vs_continuous_score=stats.spearmanr(score[scored], p)[0]))
    mt = pd.DataFrame(rows); mt.to_csv(out / "4_middle_tertile_predicted_probability.csv", index=False)
    say("\nPredicted probability of high response by tertile (high/non out-of-fold):\n" + mt.round(3).to_string(index=False))

    rows = []
    for f in [c for c in STABLE22 if c in X.columns]:
        v = X[f]; r = dict(feature=f, missing_pct=v.isna().mean() * 100)
        for k in ("non", "middle", "high"):
            r[f"mean_{k}"] = v[cls == k].mean(); r[f"sd_{k}"] = v[cls == k].std()
        ok = v.notna()
        r["kruskal_p"] = stats.kruskal(*[v[(cls == k) & ok] for k in ("non", "middle", "high")]).pvalue
        r["spearman_tertile"], r["spearman_tertile_p"] = stats.spearmanr(g[ok], v[ok])
        r["spearman_continuous"], r["spearman_continuous_p"] = stats.spearmanr(score[scored][ok], v[ok])
        rows.append(r)
    ft = pd.DataFrame(rows); ft.to_csv(out / "4_stable_features_by_tertile.csv", index=False)
    say("\nStable features across tertiles:\n" + ft[["feature", "mean_non", "mean_middle", "mean_high",
        "spearman_tertile", "spearman_continuous", "spearman_continuous_p"]].round(3).to_string(index=False))

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        panels = CORE5 + ["P(high) stable22", "P(high) ratings4"]
        fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.4))
        for ax, f in zip(axes, panels):
            v = preds["stable22"] if f == "P(high) stable22" else preds["ratings4"] if f == "P(high) ratings4" else X[f]
            data = [v[cls == k].dropna() for k in ("non", "middle", "high")]
            ax.boxplot(data, widths=.6, showfliers=False)
            for i, dd in enumerate(data):
                ax.scatter(np.random.RandomState(i).normal(i + 1, .06, len(dd)), dd, s=6, alpha=.4, color="k")
            ax.set_xticks([1, 2, 3], ["Non", "Middle", "High"]); ax.set_title(f, fontsize=9)
        fig.tight_layout(); fig.savefig(out / "4_middle_tertile.png", dpi=200)
    except Exception as e:
        say(f"(figure skipped: {e})")
    (out / "log.txt").write_text("\n".join(log))


if __name__ == "__main__":
    main()
