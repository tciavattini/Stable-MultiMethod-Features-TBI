"""
10_nested_cv.py — Nested cross-validation for the stability-based feature selection
(manuscript Table 2, Figure 4, Supplementary Table S11).

Usage:
    python 10_nested_cv.py --data ../data --out ../results/nested_cv

"""
import argparse, json, os, threading, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

OUTCOME_PREFIX = ("T2_", "diff_", "z_", "improve_", "class_")
OUTCOME_COLS = {"y", "outcome_class", "final_class", "composite_z", "composite_improvement",
                "percentile_rank", "n_domains_available", "high_count", "non_count",
                "low_count", "n_classes_ge_k", "Unnamed: 0"}
STUDY_TREATMENT = ["Cefuroxime_dose", "Rifampicin_dose", "Lymecyclin_dose", "LDN_dose",
                   "Melatonin_dose", "num_antibiotics_administered"]
SVM_GRID = [0.01, 0.1, 1, 10]
KNN_GRID = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
LASSO_GRID = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]


# ----------------------------------------------------------------------------- data
def _drop(X, feats, cont, drop_treatment):
    if not drop_treatment:
        return X, feats, cont
    keep = [j for j, f in enumerate(feats) if f not in STUDY_TREATMENT]
    cont_set = set(cont)
    return X[:, keep], [feats[j] for j in keep], [k for k, j in enumerate(keep) if j in cont_set]


def _read_continuous(path, feats):
    names = [l.strip() for l in open(path) if l.strip()]
    missing = [n for n in names if n not in feats]
    if missing:
        print(f"Warning: {len(missing)} names in {path} not found among the features")
    return sorted(feats.index(n) for n in names if n in feats)


def load(data, continuous=None, drop_treatment=False):
    data = Path(data)
    if data.is_dir():
        X = pd.read_csv(data / "dataset.csv", header=None, na_values=["nan", "NaN", ""]).to_numpy(float)
        lab = pd.read_csv(data / "labels.csv", header=None)[0].to_numpy()
        y = np.where(lab == 1, 0, 1).astype(int)        # as in cross_validation.py
        feats = pd.read_csv(data / "feature_names.csv")["feature_name"].astype(str).tolist()
        source = "pipeline folder (03_prepare_data.py output)"
    else:
        df = pd.read_pickle(data) if data.suffix in (".pkl", ".pickle") else pd.read_csv(data)
        feats = [c for c in df.columns if c not in OUTCOME_COLS and not str(c).startswith(OUTCOME_PREFIX)]
        for c in feats:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        feats = [c for c in feats if pd.api.types.is_numeric_dtype(df[c]) and not df[c].isna().all()]
        X = df[feats].to_numpy(float)
        y = df["y"].astype(int).to_numpy()
        source = str(data.name)
    cands = [Path(continuous)] if continuous else [data / "continuous_cols.txt" if data.is_dir() else data.parent / "continuous_cols.txt",
                                                    data.parent / "dataset" / "continuous_cols.txt",
                                                    data.parent.parent / "dataset" / "continuous_cols.txt"]
    path = next((c for c in cands if c.exists()), None)
    if path is not None:
        cont = _read_continuous(path, feats); csrc = str(path)
    else:
        cont = [j for j in range(X.shape[1]) if len(np.unique(X[~np.isnan(X[:, j]), j])) > 2]
        csrc = "NOT FOUND - inferred as >2 unique values (pass --continuous to use your file)"
    print(f"Input: {source}\nContinuous columns: {csrc}")
    if len(feats) != X.shape[1]:
        raise ValueError(f"feature_names ({len(feats)}) and dataset columns ({X.shape[1]}) differ")
    X, feats, cont = _drop(X, feats, cont, drop_treatment)
    return X, y, feats, cont


def impute(Xtr, Xte, cont):
    Xtr, Xte = Xtr.copy(), Xte.copy(); cs = set(cont)
    for j in range(Xtr.shape[1]):
        obs = Xtr[~np.isnan(Xtr[:, j]), j]
        f = 0.0 if len(obs) == 0 else (np.median(obs) if j in cs else stats.mode(obs, keepdims=True)[0][0])
        Xtr[np.isnan(Xtr[:, j]), j] = f
        Xte[np.isnan(Xte[:, j]), j] = f
    return Xtr, Xte


def scale(Xtr, Xte, cont):
    if not cont:
        return Xtr, Xte
    Xtr, Xte = Xtr.copy(), Xte.copy()
    m = Xtr[:, cont].mean(0); s = Xtr[:, cont].std(0); s[s == 0] = 1
    Xtr[:, cont] = (Xtr[:, cont] - m) / s
    Xte[:, cont] = (Xte[:, cont] - m) / s
    return Xtr, Xte


def sub_cont(idx, cont):
    cs = set(cont)
    return [k for k, j in enumerate(idx) if j in cs]


# ------------------------------------------------------------ single-feature scorers
def _cv_acc(make, x, y, seed):
    kf = StratifiedKFold(5, shuffle=True, random_state=seed)
    acc = []
    for a, b in kf.split(x, y):
        acc.append(accuracy_score(y[b], make().fit(x[a], y[a]).predict(x[b])))
    return np.mean(acc)


def score_clf(Xtr, ytr, Xte, yte, cont, kind, fixed_hp, seed):
    """Test-split accuracy of a one-feature SVM or k-NN (repo: run_single_scaled)."""
    cs = set(cont); out = np.zeros(Xtr.shape[1])
    for j in range(Xtr.shape[1]):
        a, b = Xtr[:, [j]], Xte[:, [j]]
        if j in cs:
            a, b = scale(a, b, [0])
        if kind == "svm":
            mk = lambda p: (lambda: SVC(kernel="linear", C=p, random_state=seed))
            grid = [0.01] if fixed_hp else SVM_GRID
        else:
            mk = lambda p: (lambda: KNeighborsClassifier(n_neighbors=min(p, len(ytr) - 1)))
            grid = [1] if fixed_hp else KNN_GRID
        best = grid[0]
        if len(grid) > 1:
            best = max(grid, key=lambda p: _cv_acc(mk(p), a, ytr, seed + 50_000 + j))
        out[j] = accuracy_score(yte, mk(best)().fit(a, ytr).predict(b))
    return out


def score_net(Xtr, ytr, Xte, yte, cont, seed):
    import torch, torch.nn as nn
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)  # one thread per worker: avoids oversubscription with joblib

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(1, 30), nn.BatchNorm1d(30), nn.ReLU(), nn.Dropout(0.1),
                                   nn.Linear(30, 30), nn.BatchNorm1d(30), nn.ReLU(), nn.Dropout(0.1),
                                   nn.Linear(30, 2))
        def forward(self, x):
            return self.f(x)

    cs = set(cont); out = np.zeros(Xtr.shape[1])
    for j in range(Xtr.shape[1]):
        a, b = Xtr[:, [j]], Xte[:, [j]]
        if j in cs:
            a, b = scale(a, b, [0])
        s = seed + 100_000 + j
        a_tr, a_val, y_tr, y_val = train_test_split(a, ytr, test_size=0.1, random_state=s, stratify=ytr)
        torch.manual_seed(s + 777)
        net = Net(); opt = torch.optim.Adam(net.parameters(), lr=0.005); lossf = nn.CrossEntropyLoss()
        T = lambda z: torch.tensor(z, dtype=torch.float32)
        best, state = -1, None
        for _ in range(10):
            net.train(); opt.zero_grad()
            lossf(net(T(a_tr)), torch.tensor(y_tr)).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                v = (net(T(a_val)).argmax(1).numpy() == y_val).mean()
            if v > best:
                best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
        net.load_state_dict(state); net.eval()
        with torch.no_grad():
            out[j] = (net(T(b)).argmax(1).numpy() == yte).mean()
    return out


def score_r2(X, y):
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        m = ~np.isnan(X[:, j])
        if m.sum() >= 2 and np.ptp(X[m, j]) > 0:
            out[j] = stats.linregress(X[m, j], y[m]).rvalue ** 2
    return out


def score_ig(Xtr, ytr, cont, n_bins=5):
    def H(v):
        p = np.bincount(v) / len(v); p = p[p > 0]
        return -(p * np.log(p)).sum()
    cs = set(cont); base = H(ytr); out = np.zeros(Xtr.shape[1])
    for j in range(Xtr.shape[1]):
        col = Xtr[:, j]; miss = np.isnan(col); code = np.zeros(len(col), int)
        obs = col[~miss]
        if obs.size:
            if j in cs:
                e = np.unique(np.quantile(obs, np.linspace(0, 1, n_bins + 1)[1:-1]))
                code[~miss] = 1 + np.digitize(obs, e)
            else:
                code[~miss] = 1 + np.searchsorted(np.unique(obs), obs)
        out[j] = base - sum(H(ytr[code == v]) * (code == v).mean() for v in np.unique(code))
    return out


def rank_desc(s):
    return pd.Series(s).rank(ascending=False, method="average").to_numpy()


# ------------------------------------------------------------------- inner selection
def _atomic_pickle(obj, path):
    tmp = Path(str(path) + ".tmp"); pd.to_pickle(obj, tmp); os.replace(tmp, path)


def _atomic_json(obj, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _load_state(state, p):
    if state is not None and Path(state).exists():
        try:
            d = pd.read_pickle(state)
            return d["next"], d["counts"], d["ranks"]
        except Exception:
            pass
    return 0, np.zeros(p), np.zeros(p)


def vendrow_select(X, y, cont, n_inner, n_shuffles, topk, thr, fixed_hp, use_net, state=None, prog=None):
    p = X.shape[1]
    start, counts, ranks = _load_state(state, p)
    for seed in range(start, n_inner):
        t_it = time.time()
        acc = {k: np.zeros(p) for k in ("svm", "knn", "net", "r2", "ig")}
        for i in range(n_shuffles):
            perm = np.random.RandomState(seed + i).permutation(len(y))
            Xs, ys = X[perm], y[perm]
            Xa, Xb, ya, yb = train_test_split(Xs, ys, test_size=0.2, random_state=seed + i, stratify=ys)
            Xa_i, Xb_i = impute(Xa, Xb, cont)
            w = 1 / (i + 1)
            acc["svm"] = acc["svm"] * (1 - w) + w * score_clf(Xa_i, ya, Xb_i, yb, cont, "svm", fixed_hp, seed + 10_000 * (i + 1))
            acc["knn"] = acc["knn"] * (1 - w) + w * score_clf(Xa_i, ya, Xb_i, yb, cont, "knn", fixed_hp, seed + 10_000 * (i + 1))
            if use_net:
                acc["net"] = acc["net"] * (1 - w) + w * score_net(Xa_i, ya, Xb_i, yb, cont, seed + 10_000 * (i + 1))
            acc["r2"] = acc["r2"] * (1 - w) + w * score_r2(Xs, ys)
            acc["ig"] = acc["ig"] * (1 - w) + w * score_ig(Xa, ya, cont)
        keys = ["svm", "knn", "r2", "ig"] + (["net"] if use_net else [])
        S = np.mean([rank_desc(acc[k]) for k in keys], axis=0)
        counts[np.argsort(S)[:topk]] += 1
        ranks += S / n_inner
        if state is not None:
            _atomic_pickle({"next": seed + 1, "counts": counts, "ranks": ranks}, state)
        if prog is not None:
            prog(seed + 1, time.time() - t_it)
    freq = counts / n_inner
    sel = np.where(freq >= thr)[0]
    if len(sel) == 0:
        sel = np.argsort(ranks)[:5]
    return sel[np.argsort(ranks[sel])], freq


def lasso_select(X, y, cont, n_inner, n_shuffles, topk, thr, state=None, prog=None):
    p = X.shape[1]
    start, counts, ranks = _load_state(state, p)
    for seed in range(start, n_inner):
        t_it = time.time()
        imp = np.zeros(p)
        for i in range(n_shuffles):
            s = seed * 1000 + i
            perm = np.random.RandomState(s).permutation(len(y))
            Xa, Xb, ya, _ = train_test_split(X[perm], y[perm], test_size=0.2, random_state=s, stratify=y[perm])
            Xa, Xb = impute(Xa, Xb, cont); Xa, Xb = scale(Xa, Xb, cont)
            mk = lambda c: (lambda: LogisticRegression(penalty="l1", C=c, solver="liblinear", max_iter=5000))
            best = max(LASSO_GRID, key=lambda c: _cv_acc(mk(c), Xa, ya, s))
            imp += np.abs(mk(best)().fit(Xa, ya).coef_[0]) / n_shuffles
        R = rank_desc(imp)
        counts[np.argsort(R)[:topk]] += 1
        ranks += R / n_inner
        if state is not None:
            _atomic_pickle({"next": seed + 1, "counts": counts, "ranks": ranks}, state)
        if prog is not None:
            prog(seed + 1, time.time() - t_it)
    freq = counts / n_inner
    sel = np.where(freq >= thr)[0]
    if len(sel) == 0:
        sel = np.argsort(ranks)[:5]
    return sel[np.argsort(ranks[sel])], freq


# --------------------------------------------------------------------- evaluation
CLASSIFIERS = {
    "LinearSVM": lambda: SVC(kernel="linear", C=1.0, random_state=42),
    "kNN": lambda: KNeighborsClassifier(n_neighbors=5),
    "DecisionTree": lambda: DecisionTreeClassifier(max_depth=5, criterion="entropy", random_state=42),
}


def evaluate(Xtr, ytr, Xte, yte, idx, cont):
    idx = list(idx); lc = sub_cont(idx, cont)
    a, b = impute(Xtr[:, idx], Xte[:, idx], lc); a, b = scale(a, b, lc)
    res = {}
    for name, mk in CLASSIFIERS.items():
        c = mk().fit(a, ytr); pred = c.predict(b)
        sc = c.predict_proba(b)[:, 1] if hasattr(c, "predict_proba") else c.decision_function(b)
        res[name] = dict(accuracy=accuracy_score(yte, pred), auc=roc_auc_score(yte, sc),
                         sensitivity=np.mean(pred[yte == 1] == 1), specificity=np.mean(pred[yte == 0] == 0))
    return res


def run_fold(k, tr, te, X, y, cont, a, ckdir=None):
    t0 = time.time()
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    vst = lst = vprog = lprog = None
    if ckdir is not None:
        pf = ckdir / f"progress_{k:03d}.json"
        info = {"fold": k, "v_done": 0, "l_done": 0, "v_sec": [], "l_sec": []}
        if pf.exists():
            try:
                info.update(json.load(open(pf)))
            except Exception:
                pass
        def _upd(key, n, sec):
            info[f"{key}_done"] = n; info[f"{key}_sec"] = (info[f"{key}_sec"] + [round(sec, 1)])[-20:]
            info["updated"] = time.time(); _atomic_json(info, pf)
        vprog = lambda n, sec: _upd("v", n, sec)
        lprog = lambda n, sec: _upd("l", n, sec)
        vst, lst = ckdir / f"inner_{k:03d}_vendrow.pkl", ckdir / f"inner_{k:03d}_lasso.pkl"
    v_sel, v_freq = vendrow_select(Xtr, ytr, cont, a.n_inner, a.n_shuffles, a.topk, a.thr, a.fixed_hp,
                                   not a.no_net, state=vst, prog=vprog)
    l_sel, l_freq = lasso_select(Xtr, ytr, cont, a.n_inner, a.n_shuffles, a.topk, a.thr, state=lst, prog=lprog)
    rows = []
    sets = {"Nested Vendrow consensus": v_sel, "Nested LASSO": l_sel, "Full set": np.arange(X.shape[1])}
    rng = np.random.RandomState(1000 + k)
    for name, idx in sets.items():
        for clf, m in evaluate(Xtr, ytr, Xte, yte, idx, cont).items():
            rows.append(dict(fold=k, feature_set=name, n_features=len(idx), classifier=clf, **m))
    rnd = [evaluate(Xtr, ytr, Xte, yte, rng.choice(X.shape[1], len(v_sel), replace=False), cont)
           for _ in range(a.n_random)]
    for clf in CLASSIFIERS:
        m = {met: np.mean([r[clf][met] for r in rnd]) for met in rnd[0][clf]}
        rows.append(dict(fold=k, feature_set="Random (same size)", n_features=len(v_sel), classifier=clf, **m))
    return rows, v_sel.tolist(), l_sel.tolist(), v_freq, l_freq, len(tr), len(te), time.time() - t0


def status(out, n_folds, n_inner, n_workers):
    ck = Path(out) / "folds"
    done = len(list(ck.glob("fold_*.pkl")))
    v = l = 0; vs, ls = [], []
    for f in ck.glob("progress_*.json"):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (ck / f"fold_{d['fold']:03d}.pkl").exists():
            continue
        v += d.get("v_done", 0); l += d.get("l_done", 0)
        vs += d.get("v_sec", []); ls += d.get("l_sec", [])
    v += done * n_inner; l += done * n_inner
    tot = 2 * n_folds * n_inner
    msg = (f"[{time.strftime('%H:%M')}] outer folds finished {done}/{n_folds} | inner iterations: "
           f"consensus {v}/{n_folds * n_inner}, LASSO {l}/{n_folds * n_inner} ({100 * (v + l) / tot:.1f}%)")
    if vs:
        v_sec = float(np.median(vs)); l_sec = float(np.median(ls)) if ls else 0.2 * v_sec
        left = ((n_folds * n_inner - v) * v_sec + (n_folds * n_inner - l) * l_sec) / max(1, n_workers)
        msg += f" | ~{v_sec:.0f}s per consensus iteration | estimated time left ~{int(left // 3600)}h{int(left % 3600 // 60):02d}m"
    return msg


def corrected_ttest(d, n_train, n_test):
    d = np.asarray(d, float); k = len(d)
    se = np.sqrt((1 / k + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else np.nan
    return d.mean(), d.mean() - stats.t.ppf(.975, k - 1) * se, d.mean() + stats.t.ppf(.975, k - 1) * se, 2 * stats.t.sf(abs(t), k - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="../data/ folder from 03_prepare_data.py (recommended), df_binary_percentile.pkl, or dataset.csv")
    ap.add_argument("--continuous", default=None, help="path to continuous_cols.txt (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--outer_splits", type=int, default=10)
    ap.add_argument("--outer_repeats", type=int, default=10)
    ap.add_argument("--n_inner", type=int, default=100)
    ap.add_argument("--n_shuffles", type=int, default=10)
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--thr", type=float, default=0.70)
    ap.add_argument("--n_random", type=int, default=100)
    ap.add_argument("--fixed_hp", action="store_true")
    ap.add_argument("--no_net", action="store_true")
    ap.add_argument("--drop_treatment", action="store_true")
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--report_every", type=float, default=5, help="minutes between progress lines")
    ap.add_argument("--status", action="store_true",
                    help="only print the progress of a run in --out (use from a second terminal)")
    a = ap.parse_args()
    out = Path(a.out)
    n_workers = os.cpu_count() if a.n_jobs == -1 else a.n_jobs
    if a.status:
        sf = out / "folds" / "settings.json"
        if not sf.exists():
            raise SystemExit(f"No run found in {out}")
        st = json.load(open(sf))
        print(status(out, st["outer_splits"] * st["outer_repeats"], st["n_inner"], n_workers))
        return
    if a.data is None:
        raise SystemExit("--data is required")
    out.mkdir(parents=True, exist_ok=True)

    X, y, feats, cont = load(a.data, a.continuous, a.drop_treatment)
    print(f"{len(y)} patients, {X.shape[1]} candidate features, {len(cont)} continuous", flush=True)
    folds = list(RepeatedStratifiedKFold(n_splits=a.outer_splits, n_repeats=a.outer_repeats,
                                         random_state=42).split(X, y))
    # Each outer fold is saved as soon as it finishes; re-running the same command resumes.
    ckpt = out / "folds"; ckpt.mkdir(exist_ok=True)
    sig = {k: v for k, v in vars(a).items() if k not in ("n_jobs", "out", "report_every", "status")}
    sig_f = ckpt / "settings.json"
    if sig_f.exists() and json.load(open(sig_f)) != sig:
        raise SystemExit(f"{out} contains folds computed with different settings:\n"
                         f"  saved: {json.load(open(sig_f))}\n  now:   {sig}\nUse a new --out folder.")
    json.dump(sig, open(sig_f, "w"), indent=2)
    def job(k, tr, te):
        r = run_fold(k, tr, te, X, y, cont, a, ckdir=ckpt)
        _atomic_pickle(r, ckpt / f"fold_{k:03d}.pkl")
        for f in (ckpt / f"inner_{k:03d}_vendrow.pkl", ckpt / f"inner_{k:03d}_lasso.pkl"):
            f.unlink(missing_ok=True)
        return r
    done = {int(f.stem.split("_")[1]) for f in ckpt.glob("fold_*.pkl")}
    todo = [(k, tr, te) for k, (tr, te) in enumerate(folds) if k not in done]
    print(f"Outer folds: {len(folds)} total, {len(done)} already done, {len(todo)} to run", flush=True)
    for f in ckpt.glob("*.tmp"):
        f.unlink()  # half-written files from an interruption
    stop = threading.Event()
    def monitor():
        while not stop.wait(a.report_every * 60):
            print(status(out, len(folds), a.n_inner, n_workers), flush=True)
    threading.Thread(target=monitor, daemon=True).start()
    print(status(out, len(folds), a.n_inner, n_workers), flush=True)
    Parallel(n_jobs=a.n_jobs, verbose=0)(delayed(job)(k, tr, te) for k, tr, te in todo)
    stop.set()
    print(status(out, len(folds), a.n_inner, n_workers), flush=True)
    res = [pd.read_pickle(ckpt / f"fold_{k:03d}.pkl") for k in range(len(folds))]

    df = pd.DataFrame([r for fold in res for r in fold[0]])
    df.to_csv(out / "fold_level_metrics.csv", index=False)
    n_tr, n_te = res[0][5], res[0][6]

    summ = []
    for (fs, clf), g in df.groupby(["feature_set", "classifier"], sort=False):
        row = dict(feature_set=fs, classifier=clf, n_features_mean=g.n_features.mean())
        for met in ("accuracy", "auc", "sensitivity", "specificity"):
            m, lo, hi, _ = corrected_ttest(g[met].values, n_tr, n_te)
            row[met] = m; row[f"{met}_ci_lo"] = lo; row[f"{met}_ci_hi"] = hi
        summ.append(row)
    summ = pd.DataFrame(summ); summ.to_csv(out / "summary.csv", index=False)

    comp = []
    for clf in CLASSIFIERS:
        for ref in ("Full set", "Random (same size)", "Nested LASSO"):
            for met in ("accuracy", "auc"):
                A = df[(df.feature_set == "Nested Vendrow consensus") & (df.classifier == clf)].sort_values("fold")[met].values
                B = df[(df.feature_set == ref) & (df.classifier == clf)].sort_values("fold")[met].values
                d, lo, hi, p = corrected_ttest(A - B, n_tr, n_te)
                comp.append(dict(classifier=clf, comparison=f"Nested Vendrow vs {ref}", metric=met,
                                 diff=d, ci_lo=lo, ci_hi=hi, p_corrected=p))
    pd.DataFrame(comp).to_csv(out / "comparisons_corrected_ttest.csv", index=False)

    # How often each feature is selected across OUTER folds (stability of the whole pipeline)
    nf = len(folds)
    vf = pd.Series(np.bincount(np.concatenate([r[1] for r in res]), minlength=X.shape[1]) / nf, index=feats)
    lf = pd.Series(np.bincount(np.concatenate([r[2] for r in res]), minlength=X.shape[1]) / nf, index=feats)
    pd.DataFrame({"vendrow_outer_freq": vf, "lasso_outer_freq": lf}).sort_values(
        "vendrow_outer_freq", ascending=False).to_csv(out / "outer_fold_selection_frequency.csv")
    json.dump(vars(a) | {"n_train": n_tr, "n_test": n_te, "n_outer_folds": nf,
                         "mean_fold_seconds": float(np.mean([r[7] for r in res]))},
              open(out / "run_config.json", "w"), indent=2)
    pd.set_option("display.width", 200)
    print(summ[["feature_set", "classifier", "n_features_mean", "accuracy", "accuracy_ci_lo",
                "accuracy_ci_hi", "auc", "auc_ci_lo", "auc_ci_hi"]].round(3).to_string(index=False))
    print(pd.DataFrame(comp).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
