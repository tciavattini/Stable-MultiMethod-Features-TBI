"""
Supplementary Figures S4 and S5 - nested cross-validation performance.
Input : table3_nested_performance.csv, written by 13_nested_alt_methods.py
        (columns feature_set, classifier, n_features_mean, accuracy, accuracy_ci_lo,
        accuracy_ci_hi, auc, auc_ci_lo, auc_ci_hi)
Output: figures/figureS4_nested_accuracy.pdf/.png  (bar chart: consensus vs full set vs random)
        figures/figureS5_nested_heatmap.pdf/.png   (AUC and accuracy by selection method and classifier)

Usage (from src/):
    python figS4_S5_nested.py [path/to/table3_nested_performance.csv]
Default input: ../results/nested_cv_full/all_methods/table3_nested_performance.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle

IN_CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../results/nested_cv_full/all_methods/table3_nested_performance.csv")
OUT_DIR = Path("figures"); OUT_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(IN_CSV)
CLF = {"LinearSVM": "Linear SVM", "kNN": "k-NN", "DecisionTree": "Decision Tree"}
CLF_ORDER = list(CLF)
nfeat = df.groupby("feature_set")["n_features_mean"].first()

# ---------------------------------------------------------------- Figure S4
CONFIGS = [("Full set", "All features (149)", "#bbbbbb", ""),
           ("Vendrow consensus", f"Consensus (mean {nfeat['Vendrow consensus']:.1f})", "#2166ac", ""),
           ("Random (same size)", "Random, same size", "#e0e0e0", "///")]
bw, gap = 0.22, 0.08
xc = np.arange(3) * (3 * bw + gap)
fig, ax = plt.subplots(figsize=(8, 4.8))
for ci, (key, lab, col, hatch) in enumerate(CONFIGS):
    sub = df[df.feature_set == key].set_index("classifier").loc[CLF_ORDER]
    xp = xc + (ci - 1) * bw
    m = sub["accuracy"].to_numpy()
    err = [m - sub["accuracy_ci_lo"].to_numpy(), sub["accuracy_ci_hi"].to_numpy() - m]
    bars = ax.bar(xp, m, width=bw, color=col, hatch=hatch, edgecolor="black", linewidth=0.6,
                  yerr=err, capsize=3, error_kw={"elinewidth": 0.9, "ecolor": "#444"}, zorder=3, label=lab)
    for r, v, e in zip(bars, m, err[1]):
        ax.text(r.get_x() + r.get_width() / 2, v + e + 0.012, f"{v:.2f}", ha="center", va="bottom",
                fontsize=7, rotation=90)
ax.axhline(0.5, color="#cc0000", ls="--", lw=1.2, zorder=2)
ax.text(xc[-1] + bw * 1.6, 0.503, "Chance (0.50)", color="#cc0000", fontsize=8, va="bottom")
ax.set_xticks(xc); ax.set_xticklabels([CLF[c] for c in CLF_ORDER], fontsize=10)
ax.set_ylabel("Accuracy (10×10 nested CV)", fontsize=10)
ax.set_ylim(0.38, 0.85); ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(title="Feature configuration", fontsize=8.5, title_fontsize=8.5, loc="upper left", framealpha=0.9)
ax.set_title("Nested cross-validation accuracy by feature configuration and classifier\n"
             "Error bars = 95% CI (Nadeau–Bengio corrected resampled t-test)", fontsize=10, fontweight="bold")
plt.tight_layout()
for ext in ("pdf", "png"):
    plt.savefig(OUT_DIR / f"figureS4_nested_accuracy.{ext}", dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------- Figure S5
ROWS = ["LASSO", "Elastic Net", "Random Forest", "Combined 3-method", "Vendrow consensus", "Full set"]
labels = [f"{r} ({nfeat[r]:.1f})" if r != "Full set" else "Full set (149)" for r in ROWS]
def mat(metric):
    return np.array([[df[(df.feature_set == r) & (df.classifier == c)][metric].iloc[0] for c in CLF_ORDER] for r in ROWS])
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"wspace": 0.6})
for ax, metric, title, cmap in ((axes[0], "auc", "AUC (10×10 nested CV)", "Blues"),
                                (axes[1], "accuracy", "Accuracy (10×10 nested CV)", "Greens")):
    M = mat(metric); vmin, vmax = 0.45, 0.75
    im = ax.imshow(M, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            b = (M[i, j] - vmin) / (vmax - vmin)
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=9, fontweight="bold",
                    color="white" if b > 0.65 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels([CLF[c] for c in CLF_ORDER], fontsize=9)
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels(labels, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    i = ROWS.index("Vendrow consensus")
    ax.add_patch(Rectangle((-0.5, i - 0.5), 3, 1, lw=1.8, ec="#333", fc="none", zorder=5))
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03); cb.ax.tick_params(labelsize=8)
fig.suptitle("Nested cross-validation performance by feature selection method and classifier\n"
             "Feature selection repeated within each training fold; mean number of selected features in parentheses; "
             "consensus row outlined", fontsize=9, fontweight="bold", y=1.03)
for ext in ("pdf", "png"):
    plt.savefig(OUT_DIR / f"figureS5_nested_heatmap.{ext}", dpi=300, bbox_inches="tight")
print("saved S4, S5")
