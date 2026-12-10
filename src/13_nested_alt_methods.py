"""
13_nested_alt_methods.py — Completes the nested cross-validation for ALL feature-selection
methods of Table 2 and produces the nested ROC curves (Figure 4) and the data for
Supplementary Figures S4-S5 and Supplementary Table S11.

Usage (from src/):
    python 13_nested_alt_methods.py --run_dir ../results/nested_cv_full
"""
import argparse, importlib.util, json, os, threading, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")

_spec = importlib.util.spec_from_file_location("nc", Path(__file__).with_name("10_nested_cv.py"))
nc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(nc)

EN_C = [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
EN_L1 = [0.1, 0.3, 0.5, 0.7, 0.9]
RF_GRID = [(n, d) for n in (100, 200, 500) for d in (None, 5, 10)]
METHODS = ["LASSO", "Elastic Net", "Random Forest", "Combined 3-method"]
ORDER = ["Vendrow consensus"] + METHODS + ["Full set", "Random (same size)"]


# ------------------------------------------------- importance functions (as in script 06)
def _best(grid, make, X, y, seed):
    kf = StratifiedKFold(5, shuffle=True, random_state=seed)
    best, best_s = grid[0], -1
    for g in grid:
        s = np.mean([make(g).fit(X[a], y[a]).score(X[b], y[b]) for a, b in kf.split(X, y)])
        if s > best_s:
            best, best_s = g, s
    return best


def importances(Xtr, ytr, cont, seed):
    """LASSO, Elastic Net and RF importances on one 80% training split (script 06 logic)."""
    Xi, _ = nc.impute(Xtr, Xtr[:1], cont)
    Xs, _ = nc.scale(Xi, Xi[:1], cont)
    lasso = lambda c: LogisticRegression(penalty="l1", C=c, solver="liblinear", max_iter=5000)
    c = _best(nc.LASSO_GRID, lasso, Xs, ytr, seed)
    imp_l = np.abs(lasso(c).fit(Xs, ytr).coef_[0])
    enet = lambda g: SGDClassifier(loss="log_loss", penalty="elasticnet", alpha=1.0 / g[0], l1_ratio=g[1],
                                   max_iter=5000, random_state=seed, tol=1e-4)
    g = _best([(c_, l_) for c_ in EN_C for l_ in EN_L1], enet, Xs, ytr, seed)
    imp_e = np.abs(enet(g).fit(Xs, ytr).coef_[0])
    rf = lambda g: RandomForestClassifier(n_estimators=g[0], max_depth=g[1], random_state=seed,
                                          n_jobs=1, max_features="sqrt")
    g = _best(RF_GRID, rf, Xi, ytr, seed)
    imp_r = rf(g).fit(Xi, ytr).feature_importances_
    return imp_l, imp_e, imp_r


def alt_select(X, y, cont, n_inner, n_shuffles, topk, thr, state=None, prog=None):
    """Stability selection for LASSO, EN, RF and their combined consensus, on the rows passed in."""
    p = X.shape[1]; keys = METHODS
    st = {"next": 0, "counts": {k: np.zeros(p) for k in keys}, "ranks": {k: np.zeros(p) for k in keys}}
    if state is not None and Path(state).exists():
        try:
            st = pd.read_pickle(state)
        except Exception:
            pass
    for seed in range(st["next"], n_inner):
        t_it = time.time(); acc = {k: np.zeros(p) for k in keys[:3]}
        for i in range(n_shuffles):
            s = seed * 1000 + i
            perm = np.random.RandomState(s).permutation(len(y))
            Xa, _, ya, _ = train_test_split(X[perm], y[perm], test_size=0.2, random_state=s, stratify=y[perm])
            for k, imp in zip(keys[:3], importances(Xa, ya, cont, s)):
                acc[k] += imp / n_shuffles
        R = {k: nc.rank_desc(acc[k]) for k in keys[:3]}
        R["Combined 3-method"] = (R["LASSO"] + R["Elastic Net"] + R["Random Forest"]) / 3.0
        for k in keys:
            st["counts"][k][np.argsort(R[k])[:topk]] += 1
            st["ranks"][k] += R[k] / n_inner
        st["next"] = seed + 1
        if state is not None:
            nc._atomic_pickle(st, state)
        if prog is not None:
            prog(seed + 1, time.time() - t_it)
    out = {}
    for k in keys:
        freq = st["counts"][k] / n_inner
        sel = np.where(freq >= thr)[0]
        if len(sel) == 0:
            sel = np.argsort(st["ranks"][k])[:5]
        out[k] = (sel[np.argsort(st["ranks"][k][sel])], freq)
    return out


# ----------------------------------------------------------------------- evaluation
def evaluate_scores(Xtr, ytr, Xte, yte, idx, cont):
    idx = list(idx); lc = nc.sub_cont(idx, cont)
    a, b = nc.impute(Xtr[:, idx], Xte[:, idx], lc); a, b = nc.scale(a, b, lc)
    res = {}
    for name, mk in nc.CLASSIFIERS.items():
        c = mk().fit(a, ytr); pred = c.predict(b)
        sc = c.predict_proba(b)[:, 1] if hasattr(c, "predict_proba") else c.decision_function(b)
        res[name] = (dict(accuracy=accuracy_score(yte, pred), auc=roc_auc_score(yte, sc),
                          sensitivity=np.mean(pred[yte == 1] == 1), specificity=np.mean(pred[yte == 0] == 0)), sc)
    return res


def run_fold(k, tr, te, X, y, cont, cfg, v_sel, ck):
    t0 = time.time()
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    pf = ck / f"progress_{k:03d}.json"
    info = {"fold": k, "done": 0, "sec": []}
    if pf.exists():
        try:
            info.update(json.load(open(pf)))
        except Exception:
            pass
    def prog(n, sec):
        info["done"] = n; info["sec"] = (info["sec"] + [round(sec, 1)])[-20:]; nc._atomic_json(info, pf)
    sel = alt_select(Xtr, ytr, cont, cfg["n_inner"], cfg["n_shuffles"], cfg["topk"], cfg["thr"],
                     state=ck / f"inner_{k:03d}.pkl", prog=prog)
    sets = {"Vendrow consensus": np.asarray(v_sel)}
    sets.update({m: sel[m][0] for m in METHODS})
    sets["Full set"] = np.arange(X.shape[1])
    rows, scores = [], []
    for name, idx in sets.items():
        for clf, (m, sc) in evaluate_scores(Xtr, ytr, Xte, yte, idx, cont).items():
            rows.append(dict(fold=k, feature_set=name, n_features=len(idx), classifier=clf, **m))
            scores += [dict(fold=k, patient=int(i), y=int(t), feature_set=name, classifier=clf, score=float(s))
                       for i, t, s in zip(te, yte, sc)]
    rng = np.random.RandomState(1000 + k)  # same random subsets as 10_nested_cv.py
    rnd = [evaluate_scores(Xtr, ytr, Xte, yte, rng.choice(X.shape[1], len(v_sel), replace=False), cont)
           for _ in range(cfg["n_random"])]
    for clf in nc.CLASSIFIERS:
        m = {met: np.mean([r[clf][0][met] for r in rnd]) for met in rnd[0][clf][0]}
        rows.append(dict(fold=k, feature_set="Random (same size)", n_features=len(v_sel), classifier=clf, **m))
    freqs = {m: sel[m][1] for m in METHODS}
    sels = {m: sel[m][0].tolist() for m in METHODS}
    return dict(rows=rows, scores=scores, sels=sels, freqs=freqs, n_tr=len(tr), n_te=len(te),
                sec=time.time() - t0)


def status(out, n_folds, n_inner, n_workers):
    ck = Path(out) / "folds"
    done = len(list(ck.glob("fold_*.pkl")))
    it = done * n_inner; secs = []
    for f in ck.glob("progress_*.json"):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not (ck / f"fold_{d['fold']:03d}.pkl").exists():
            it += d.get("done", 0); secs += d.get("sec", [])
    tot = n_folds * n_inner
    msg = (f"[{time.strftime('%H:%M')}] outer folds finished {done}/{n_folds} | inner iterations "
           f"{it}/{tot} ({100 * it / tot:.1f}%)")
    if secs:
        s = float(np.median(secs)); left = (tot - it) * s / max(1, n_workers)
        msg += f" | ~{s:.0f}s per iteration | estimated time left ~{int(left // 3600)}h{int(left % 3600 // 60):02d}m"
    return msg


# ------------------------------------------------------------------------ figures
def figures(out, scores, df, n_splits):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as e:
        print(f"(figures skipped: {e})"); return
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    curves = [("Vendrow consensus", c) for c in nc.CLASSIFIERS] + [("Full set", "LinearSVM")]
    styles = {"LinearSVM": "-", "kNN": "--", "DecisionTree": ":"}
    for (fs, clf) in curves:
        s = scores[(scores.feature_set == fs) & (scores.classifier == clf)].copy()
        s["repeat"] = s.fold // n_splits
        tprs, aucs = [], []
        for _, g in s.groupby("repeat"):
            fpr, tpr, _ = roc_curve(g.y, g.score)
            tprs.append(np.interp(grid, fpr, tpr)); tprs[-1][0] = 0
            aucs.append(roc_auc_score(g.y, g.score))
        m, sd = np.mean(tprs, 0), np.std(tprs, 0)
        col = "0.55" if fs == "Full set" else None
        lab = f"{'Full set' if fs == 'Full set' else 'Consensus'} – {clf} (AUC {np.mean(aucs):.2f})"
        ln, = ax.plot(grid, m, styles[clf], color=col, label=lab)
        ax.fill_between(grid, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=ln.get_color(), alpha=.12)
    ax.plot([0, 1], [0, 1], color="0.75", lw=.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Nested cross-validation ROC curves", fontsize=10); ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig4_nested_roc.{ext}", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, constrained_layout=True)
    for ax, met in zip(axes, ("accuracy", "auc")):
        t = df.groupby(["feature_set", "classifier"])[met].mean().unstack().reindex(ORDER)[list(nc.CLASSIFIERS)]
        im = ax.imshow(t.values, cmap="Blues", vmin=0.45, vmax=0.70, aspect="auto")
        ax.set_xticks(range(t.shape[1]), ["Linear SVM", "k-NN", "Dec. Tree"])
        ax.set_yticks(range(t.shape[0]), t.index)
        if met == "auc":
            ax.tick_params(labelleft=False)
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                ax.text(j, i, f"{t.values[i, j]:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if t.values[i, j] > 0.63 else "black")
        ax.set_title("Accuracy" if met == "accuracy" else "AUC", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=.8); fig.suptitle("Nested cross-validation performance", fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figS5_nested_heatmap.{ext}", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="output folder of 10_nested_cv.py")
    ap.add_argument("--out", default=None, help="default: <run_dir>/all_methods")
    ap.add_argument("--n_inner", type=int, default=None, help="default: same as the 10_nested_cv.py run")
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--report_every", type=float, default=5)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    run = Path(a.run_dir); out = Path(a.out) if a.out else run / "all_methods"
    cfg = json.load(open(run / "folds" / "settings.json"))
    if a.n_inner:
        cfg["n_inner"] = a.n_inner
    n_folds = cfg["outer_splits"] * cfg["outer_repeats"]
    n_workers = os.cpu_count() if a.n_jobs == -1 else a.n_jobs
    if a.status:
        print(status(out, n_folds, cfg["n_inner"], n_workers)); return

    X, y, feats, cont = nc.load(cfg["data"], cfg.get("continuous"), cfg.get("drop_treatment", False))
    folds = list(RepeatedStratifiedKFold(n_splits=cfg["outer_splits"], n_repeats=cfg["outer_repeats"],
                                         random_state=42).split(X, y))
    missing = [k for k in range(n_folds) if not (run / "folds" / f"fold_{k:03d}.pkl").exists()]
    if missing:
        raise SystemExit(f"The 10_nested_cv.py run in {run} is incomplete ({len(missing)} folds missing).")
    base = {k: pd.read_pickle(run / "folds" / f"fold_{k:03d}.pkl") for k in range(n_folds)}

    ck = out / "folds"; ck.mkdir(parents=True, exist_ok=True)
    sig_f = ck / "settings.json"
    if sig_f.exists() and json.load(open(sig_f)) != cfg:
        raise SystemExit(f"{out} contains results computed with different settings. Use a new --out folder.")
    json.dump(cfg, open(sig_f, "w"), indent=2)
    for f in ck.glob("*.tmp"):
        f.unlink()
    print(f"{len(y)} patients, {X.shape[1]} features | outer folds reused from {run} | "
          f"inner iterations per fold: {cfg['n_inner']}", flush=True)

    def job(k, tr, te):
        r = run_fold(k, tr, te, X, y, cont, cfg, base[k][1], ck)
        nc._atomic_pickle(r, ck / f"fold_{k:03d}.pkl")
        (ck / f"inner_{k:03d}.pkl").unlink(missing_ok=True)
    todo = [(k, tr, te) for k, (tr, te) in enumerate(folds) if not (ck / f"fold_{k:03d}.pkl").exists()]
    print(f"Outer folds: {n_folds} total, {n_folds - len(todo)} already done, {len(todo)} to run", flush=True)
    stop = threading.Event()
    def monitor():
        while not stop.wait(a.report_every * 60):
            print(status(out, n_folds, cfg["n_inner"], n_workers), flush=True)
    threading.Thread(target=monitor, daemon=True).start()
    print(status(out, n_folds, cfg["n_inner"], n_workers), flush=True)
    Parallel(n_jobs=a.n_jobs, verbose=0)(delayed(job)(k, tr, te) for k, tr, te in todo)
    stop.set()
    res = [pd.read_pickle(ck / f"fold_{k:03d}.pkl") for k in range(n_folds)]

    # ---- tables
    df = pd.DataFrame([r for f in res for r in f["rows"]])
    df.to_csv(out / "fold_level_metrics.csv", index=False)
    n_tr, n_te = res[0]["n_tr"], res[0]["n_te"]
    rows = []
    for fs in ORDER:
        for clf in nc.CLASSIFIERS:
            g = df[(df.feature_set == fs) & (df.classifier == clf)]
            r = dict(feature_set=fs, classifier=clf, n_features_mean=round(g.n_features.mean(), 1))
            for met in ("accuracy", "auc", "sensitivity", "specificity"):
                m, lo, hi, _ = nc.corrected_ttest(g[met].values, n_tr, n_te)
                r[met] = m; r[f"{met}_ci_lo"] = lo; r[f"{met}_ci_hi"] = hi
                r[f"{met}_formatted"] = f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
            rows.append(r)
    t3 = pd.DataFrame(rows); t3.to_csv(out / "table3_nested_performance.csv", index=False)

    comp = []
    for fs in ORDER[:5]:
        for ref in ["Vendrow consensus", "Full set", "Random (same size)"]:
            if fs == ref:
                continue
            for clf in nc.CLASSIFIERS:
                for met in ("accuracy", "auc"):
                    A = df[(df.feature_set == fs) & (df.classifier == clf)].sort_values("fold")[met].values
                    B = df[(df.feature_set == ref) & (df.classifier == clf)].sort_values("fold")[met].values
                    d, lo, hi, p = nc.corrected_ttest(A - B, n_tr, n_te)
                    comp.append(dict(feature_set=fs, reference=ref, classifier=clf, metric=met,
                                     diff=d, ci_lo=lo, ci_hi=hi, p_corrected=p))
    pd.DataFrame(comp).to_csv(out / "comparisons_corrected_ttest.csv", index=False)

    freq = {"Vendrow consensus": np.bincount(np.concatenate([base[k][1] for k in range(n_folds)]),
                                             minlength=X.shape[1]) / n_folds}
    for m in METHODS:
        freq[m] = np.bincount(np.concatenate([f["sels"][m] for f in res]), minlength=X.shape[1]) / n_folds
    pd.DataFrame(freq, index=feats).sort_values("Vendrow consensus", ascending=False).to_csv(
        out / "selection_frequency_all_methods.csv")

    chk = [dict(fold=k, jaccard_lasso_10_vs_13=len(set(base[k][2]) & set(res[k]["sels"]["LASSO"])) /
                max(1, len(set(base[k][2]) | set(res[k]["sels"]["LASSO"])))) for k in range(n_folds)]
    chk = pd.DataFrame(chk); chk.to_csv(out / "lasso_consistency_check.csv", index=False)

    scores = pd.DataFrame([s for f in res for s in f["scores"]])
    scores.to_csv(out / "oof_scores.csv", index=False)
    figures(out, scores, df, cfg["outer_splits"])

    pd.set_option("display.width", 220)
    print("\nTable 3 (nested):")
    print(t3[["feature_set", "classifier", "n_features_mean", "accuracy_formatted", "auc_formatted"]].to_string(index=False))
    print(f"\nLASSO consistency with 10_nested_cv.py: mean Jaccard {chk.jaccard_lasso_10_vs_13.mean():.3f} "
          "(1.000 = identical selections)")
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
