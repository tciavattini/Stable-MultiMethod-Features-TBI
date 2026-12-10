"""
fig5_violin_phenotype.py - Figure 5 (main text).

Inputs : ../results/additional/univariate_all/univariate_all_features.csv, ../data/ (03_prepare_data.py)
Usage  : python fig5_violin_phenotype.py   (from src/)
Output : figures/figure5_violin_phenotype.pdf / .png / .tiff (300 dpi)
"""

import numpy as np
import pandas as pd
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from pathlib import Path
import csv

# ── GLOBAL FONT SIZES — applied to everything automatically ──────────────────
plt.rcParams.update({
    "font.size":          17,
    "axes.titlesize":     18,
    "axes.labelsize":     16,
    "xtick.labelsize":    15,
    "ytick.labelsize":    15,
    "legend.fontsize":    16,
    "figure.titlesize":   18,
})

# ── paths ─────────────────────────────────────────────────────────────────────
# q-values across all 147 testable features
#       (put the correct path to the file on your computer)
UNIVARIATE_CSV    = Path("../results/additional/univariate_all/univariate_all_features.csv")  # 14_univariate_all_features.py
# original phenotype file, used only for the publication names of the features
PHENOTYPE_CSV     = Path("../results/phenotype_analysis/phenotype_stable_features.csv")  # 08_phenotype_analysis.py (optional)
DATASET_CSV       = Path("../data/dataset.csv")
LABELS_CSV        = Path("../data/labels.csv")
FEATURE_NAMES_CSV = Path("../data/feature_names.csv")
OUT_DIR           = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── [NEW] features to plot: the 7 features of the original figure ────────────
FEATURES = [
    "T0_severe_fatigue_rate",
    "T0_mood_rate",
    "Q20. Swglands",
    "num_neurological_symp",
    "T0_muscle_pain_rate",
    "Q27. Lighthead.",
    "T0_symp_today_rate",
]
WELLBEING = {"T0_mood_rate", "T0_symp_today_rate"}      # higher = better
FALLBACK_NAMES = {
    "T0_severe_fatigue_rate": "Severe Fatigue Severity",
    "T0_mood_rate":           "Mood Severity",
    "Q20. Swglands":          "Swollen Glands",
    "num_neurological_symp":  "Number of Neurological Symptoms",
    "T0_muscle_pain_rate":    "Muscle Pain Severity",
    "Q27. Lighthead.":        "Lightheadedness",
    "T0_symp_today_rate":     "Overall Symptom Severity",
}

# ── [NEW] load q-values across all features ──────────────────────────────────
uni = pd.read_csv(UNIVARIATE_CSV).set_index("feature")
missing = [f for f in FEATURES if f not in uni.index]
if missing:
    raise ValueError(f"Features not found in {UNIVARIATE_CSV}: {missing}")

pub_names = dict(FALLBACK_NAMES)
if PHENOTYPE_CSV.exists():
    phen = pd.read_csv(PHENOTYPE_CSV)
    if "feature_publication" in phen.columns:
        pub_names.update(dict(zip(phen["feature"], phen["feature_publication"])))

sig = pd.DataFrame({
    "feature":             FEATURES,
    "feature_publication": [pub_names[f] for f in FEATURES],
    "cohens_d":            [uni.loc[f, "cohens_d"] for f in FEATURES],
    "q_value":             [uni.loc[f, "q_all_features"] for f in FEATURES],
})
sig["abs_d"] = sig["cohens_d"].abs()
sig = sig.sort_values(["q_value", "abs_d"], ascending=[True, False]).reset_index(drop=True)
print(sig[["feature", "cohens_d", "q_value"]])

# ── load raw data ─────────────────────────────────────────────────────────────
with open(DATASET_CSV, "r") as f:
    data = [[float(x) if x not in ("nan", "NaN", "") else np.nan for x in row]
            for row in csv.reader(f)]
X = np.array(data, dtype=float)

with open(LABELS_CSV, "r") as f:
    labels = [int(row[0]) for row in csv.reader(f)]
y = np.array(labels, dtype=int)

if set(np.unique(y)) == {1, 3}:
    y = np.where(y == 1, 0, 1)

feature_names = pd.read_csv(FEATURE_NAMES_CSV)["feature_name"].tolist()
name_to_idx   = {n: i for i, n in enumerate(feature_names)}

# ── colours ───────────────────────────────────────────────────────────────────
GROUP_COLORS = {
    "High responders": "#2166ac",
    "Non-responders":  "#d6604d",
}
GROUP_LABELS = {0: "Non-responders", 1: "High responders"}
GROUP_ORDER  = ["Non-responders", "High responders"]

# ── layout ────────────────────────────────────────────────────────────────────
N_COLS  = 4
N_ROWS  = 2
PANEL_W = 3.8
PANEL_H = 5.2

fig_w = PANEL_W * N_COLS
fig_h = PANEL_H * N_ROWS + 4.5   # [NEW] taller, for the longer titles

fig = plt.figure(figsize=(fig_w, fig_h))

gs = gridspec.GridSpec(
    N_ROWS, N_COLS, figure=fig,
    hspace=0.85,                     # [NEW] more space for the longer titles
    wspace=0.45,
    top=0.82, bottom=0.17,
    left=0.07, right=0.98,
)

# ── draw panels ───────────────────────────────────────────────────────────────
for panel_idx, (_, row) in enumerate(sig.iterrows()):
    r_idx = panel_idx // N_COLS
    c_idx = panel_idx  % N_COLS

    feat_raw = row["feature"]
    feat_pub = row["feature_publication"]
    cohens_d = row["cohens_d"]
    q_val    = row["q_value"]

    ax = fig.add_subplot(gs[r_idx, c_idx])

    if feat_raw not in name_to_idx:
        ax.set_title(feat_pub)
        ax.axis("off")
        continue

    col_idx = name_to_idx[feat_raw]
    x_col   = X[:, col_idx]

    data_groups = {}
    for grp_val, grp_label in GROUP_LABELS.items():
        mask = (y == grp_val) & ~np.isnan(x_col)
        data_groups[grp_label] = x_col[mask]

    # ── violin ────────────────────────────────────────────────────────────────
    positions = [0, 1]
    parts = ax.violinplot(
        [data_groups[g] for g in GROUP_ORDER],
        positions=positions,
        widths=0.65,
        showmedians=False,
        showextrema=False,
    )
    for pc, grp in zip(parts["bodies"], GROUP_ORDER):
        pc.set_facecolor(GROUP_COLORS[grp])
        pc.set_alpha(0.45)
        pc.set_edgecolor("none")

    # ── box plot overlay ──────────────────────────────────────────────────────
    bp = ax.boxplot(
        [data_groups[g] for g in GROUP_ORDER],
        positions=positions,
        widths=0.18,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=2.5),
        whiskerprops=dict(linewidth=1.6, color="#444"),
        capprops=dict(linewidth=1.6, color="#444"),
        flierprops=dict(marker="", markersize=0),
    )
    for patch, grp in zip(bp["boxes"], GROUP_ORDER):
        patch.set_facecolor(GROUP_COLORS[grp])
        patch.set_alpha(0.75)

    # ── strip plot ────────────────────────────────────────────────────────────
    rng = np.random.RandomState(42)
    for pos, grp in zip(positions, GROUP_ORDER):
        vals   = data_groups[grp]
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(
            np.full(len(vals), pos) + jitter,
            vals,
            s=18, alpha=0.35,
            color=GROUP_COLORS[grp],
            zorder=5, linewidths=0,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(["Non-resp.", "High resp."])
    ax.set_xlim(-0.6, 1.6)
    ax.spines[["top", "right"]].set_visible(False)

    # ── TITLE  [NEW: asterisk if q < 0.05; note for well-being scales] ────────
    wrapped = "\n".join(textwrap.wrap(feat_pub, width=18))
    if q_val < 0.05:
        wrapped += "*"
    if feat_raw in WELLBEING:
        wrapped += "\n(higher = better)"
    ax.set_title(wrapped, fontweight="bold", pad=10, loc="center", linespacing=1.3)

    # ── STATS below x-axis ────────────────────────────────────────────────────
    direction = "↑ High resp." if cohens_d > 0 else "↑ Non-resp."
    q_fmt     = f"q = {q_val:.3f}" if q_val >= 0.001 else "q < 0.001"
    d_fmt     = f"d = {cohens_d:+.2f}"

    ax.set_xlabel(f"{d_fmt}  |  {q_fmt}\n{direction}", labelpad=6, color="#444444")

# ── hide unused panels ────────────────────────────────────────────────────────
n_total = N_ROWS * N_COLS
for extra in range(len(sig), n_total):
    ax_empty = fig.add_subplot(gs[extra // N_COLS, extra % N_COLS])
    ax_empty.axis("off")

# ── shared group legend ───────────────────────────────────────────────────────
legend_patches = [
    mpatches.Patch(facecolor=GROUP_COLORS[g], label=g, alpha=0.85)
    for g in GROUP_ORDER
]
fig.legend(
    handles=legend_patches,
    loc="lower center",
    ncol=2,
    framealpha=0.92,
    edgecolor="#cccccc",
    bbox_to_anchor=(0.5, 0.01),
)

# ── suptitle  [NEW] ──────────────────────────────────────────────────────────
fig.suptitle(
    "Stable features with the largest between-group effect sizes\n"
    "(q: FDR correction across all 147 candidate features; * q < 0.05)",
    fontweight="bold", y=0.97,
)

plt.savefig(OUT_DIR / "figure5_violin_phenotype.pdf", bbox_inches="tight")
plt.savefig(OUT_DIR / "figure5_violin_phenotype.png", dpi=300, bbox_inches="tight")
plt.savefig(OUT_DIR / "figure5_violin_phenotype.tiff", dpi=300, bbox_inches="tight",
            pil_kwargs={"compression": "tiff_lzw"})
print("Saved: figures/figure5_violin_phenotype.pdf  +  .png  +  .tiff")
plt.close()
