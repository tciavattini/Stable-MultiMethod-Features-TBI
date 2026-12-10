"""
15_selection_bias_simulation.py - Selection-bias simulation (Supplementary Section S15).

Usage (from src/):  python 15_selection_bias_simulation.py 
"""
import numpy as np
from scipy import stats
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

def select(X, y, k=22):
    # pick the k features that best separate the two groups (univariate t-test)
    t = np.abs(stats.ttest_ind(X[y == 1], X[y == 0]).statistic)
    return np.argsort(-t)[:k]

def cv_auc(X, y, nested, seed):
    aucs = []
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y):
        feats = select(X[tr], y[tr]) if nested else FEATS
        clf = SVC(kernel="linear", C=1).fit(X[tr][:, feats], y[tr])
        aucs.append(roc_auc_score(y[te], clf.decision_function(X[te][:, feats])))
    return np.mean(aucs)

res = {"non_nested": [], "nested": []}
for s in range(50):
    rng = np.random.RandomState(s)
    X = rng.normal(size=(141, 149))          # 149 features of pure noise
    y = np.r_[np.ones(71), np.zeros(70)].astype(int)   # labels unrelated to X
    FEATS = select(X, y)                      # selection on ALL 141 patients
    res["non_nested"].append(cv_auc(X, y, False, s))
    res["nested"].append(cv_auc(X, y, True, s))
for k, v in res.items():
    print(f"{k:11s} mean AUC {np.mean(v):.3f}  (range {np.min(v):.3f}-{np.max(v):.3f})")
