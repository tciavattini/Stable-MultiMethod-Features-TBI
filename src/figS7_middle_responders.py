"""
figS7_middle_responders.py - Supplementary Figure S7 (predicted probability of high response
by response tertile).

Usage (from src/):
    python figS7_middle_responders.py --raw ../dataset/df_ready.pkl
Options:
    --raw   the 301-patient file used by 02_outcome_classification.py (.pkl or .csv)
    --out   output folder (default: figures)
Output: figures/figureS7_middle_responders.pdf / .png and figures/per_patient_predictions.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import kruskal, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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



ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="../dataset/df_ready.pkl")
ap.add_argument("--out", default="figures")
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

raw = read_any(a.raw)
raw = raw[~raw.index.duplicated()]
score = composite(raw)
scored = score.dropna().index
cls = tertiles(score[scored])
print(f"Patients: {len(raw)}; scored: {len(scored)}; high/middle/non = "
      f"{(cls == 'high').sum()}/{(cls == 'middle').sum()}/{(cls == 'non').sum()}  (expected 71/70/70)")
X = numeric_features(raw).loc[scored]
missing = [c for c in STABLE22 + RATINGS if c not in X.columns]
if missing:
    print("WARNING - columns not found in the raw file:", missing)
ext = cls[cls != "middle"].index; mid = cls[cls == "middle"].index
y = (cls[ext] == "high").astype(int)
preds = {}
for name, cols in {"stable22": [c for c in STABLE22 if c in X.columns], "ratings4": RATINGS}.items():
    p = pd.Series(np.nan, index=scored)
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=42).split(ext, y):
        p[ext[te]] = fit_predict(X.loc[ext[tr], cols], y.iloc[tr], X.loc[ext[te], cols])
    p[mid] = fit_predict(X.loc[ext, cols], y, X.loc[mid, cols])
    preds[name] = p
df = pd.DataFrame({"group": cls[scored], "p_stable22": preds["stable22"], "p_ratings4": preds["ratings4"]})
df.to_csv(OUT / "per_patient_predictions.csv", index_label="patient")
med = df.groupby("group")[["p_stable22", "p_ratings4"]].median().loc[["non", "middle", "high"]].round(2)
print("Median predicted probability (expected: stable22 0.40/0.50/0.68; ratings4 0.39/0.53/0.57):")
print(med.to_string())

# ------------------------------------------------------------------ figure
ORDER = ["non", "middle", "high"]
NAMES = {"non": "Non-responders", "middle": "Middle\nresponders", "high": "High responders"}
COL = {"non": "#d6604d", "middle": "#999999", "high": "#2166ac"}
PANELS = [("p_stable22", "22 stable features"), ("p_ratings4", "Four baseline symptom ratings")]

fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
rng = np.random.RandomState(42)
for ax, (col, title) in zip(axes, PANELS):
    vals = [df.loc[df.group == g, col].dropna().to_numpy() for g in ORDER]
    parts = ax.violinplot(vals, positions=range(3), widths=0.7, showextrema=False)
    for pc, g in zip(parts["bodies"], ORDER):
        pc.set_facecolor(COL[g]); pc.set_alpha(0.4); pc.set_edgecolor("none")
    bp = ax.boxplot(vals, positions=range(3), widths=0.2, patch_artist=True, flierprops=dict(marker=""),
                    medianprops=dict(color="black", lw=2))
    for b, g in zip(bp["boxes"], ORDER):
        b.set_facecolor(COL[g]); b.set_alpha(0.75)
    for k, (v, g) in enumerate(zip(vals, ORDER)):
        ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=12, alpha=0.35, color=COL[g], lw=0, zorder=4)
        ax.text(k, 1.03, f"median {np.median(v):.2f}\n(n = {len(v)})", ha="center", va="bottom", fontsize=9)
    H, p = kruskal(*vals)
    codes = df.group.map({"non": 0, "middle": 1, "high": 2})
    rho, p_rho = spearmanr(codes, df[col], nan_policy="omit")
    p_txt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    ax.set_title(f"{title}\nKruskal–Wallis {p_txt}; Spearman ρ = {rho:.2f}", fontsize=11, fontweight="bold", pad=34)
    ax.set_xticks(range(3)); ax.set_xticklabels([NAMES[g] for g in ORDER])
    ax.axhline(0.5, color="#cc0000", ls="--", lw=1)
    ax.set_ylim(-0.02, 1.15); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Predicted probability of high response")
plt.tight_layout()
for ext in ("pdf", "png"):
    plt.savefig(OUT / f"figureS7_middle_responders.{ext}", dpi=300, bbox_inches="tight")
print(f"Saved {OUT / 'figureS7_middle_responders.pdf'} and .png")
