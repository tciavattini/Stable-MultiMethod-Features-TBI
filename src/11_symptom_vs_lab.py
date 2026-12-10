"""
11_symptom_vs_lab.py — Feature families and incremental value over baseline severity
(Supplementary Tables S18-S20, Supplementary Data 1 sheets C-E).

Usage (from src/):
    python 11_symptom_vs_lab.py --data ../data --out ../results/additional/symptom_vs_lab
"""
import argparse, importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC
from statsmodels.stats.multitest import multipletests

_spec = importlib.util.spec_from_file_location("nc", Path(__file__).with_name("10_nested_cv.py"))
nc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(nc)

RATINGS = ["T0_severe_fatigue_rate", "T0_muscle_pain_rate", "T0_symp_today_rate", "T0_mood_rate"]
SYMPTOM_ITEMS = ["Q15 Bulls Eye", "Q16. Rash", "Q17. Sweats", "Q18 Sore throat", "Q19. Headac",
    "Q20. Swglands", "Q21. Sev Fat", "Q24. Chest P.", "Q25. ShortB", "Q26. Palpit", "Q27. Lighthead.",
    "Q28. JointP", "Q29.Moving", "Q30. Intensity", "Q31. JointSw", "Q32. MuscW.le", "Q33.MuscP",
    "Q35Facial", "Q36ArmHan", "Q37Numbn", "Q38Concen", "Q39Sleep", "Q40Vision", "Q41. Neck",
    "Q42Tinnit", "Q43Person", "Q44Mood", "Q46Anger", "Q47Anxiety", "num_skin_symp",
    "num_general_wellbeing_symp", "num_cardiac_symp", "num_rheumatological_symp",
    "num_neurological_symp", "num_psychological_symp", "num_total_symptoms"]
IMMUNE = ["CD3%", "CD3Total", "CD8%", "CD8-Suppr", "CD4%", "CD4-Helper", "CD19Bcell", "CD19%",
          "H/SRATIO", "CD57+NKCELLS", "IgG", "IgA", "IgM"]
ROUTINE = ["HgB", "Platelets", "neutrophils", "Lymphocytes", "WCC", "RF", "CRP", "Iron", "Transf",
           "%transsat", "Ferritin", "Folate", "CK", "FT4", "TSH"]
SEROLOGY = ["b.burg+afz+gar.IgG", "b.burg+afz+gar+IgM", "B.Burg Round Body IgG", "B.Burg Round body IgM",
            "BaB M IgG", "BaB M IgM", "Bart H IgG", "Bart H IgM", "Ehrl C IgG", "Ehrl IgM", "Rick Ak IgG",
            "Rick Ak IgM", "num_positive_markers", "sero_tested_count"]
STABLE22 = ["T0_severe_fatigue_rate", "num_neurological_symp", "Q20. Swglands", "T0_muscle_pain_rate",
            "T0_mood_rate", "Q27. Lighthead.", "Q47Anxiety", "T0_symp_today_rate", "Q35Facial",
            "Q53_antib_symp_improv", "Q42Tinnit", "num_total_symptoms", "Q40Vision", "CD8%", "Other_empl",
            "age", "CD3%", "Q12_trt_care_rate", "cardiac_symp", "Q30. Intensity",
            "Q55_alternative_trt_success", "BaB M IgG"]
CORE_LAB_ALT = ["CD8%", "CD3%", "TSH", "RF", "Ferritin", "Folate", "IgM"]  # lab features chosen by >= 3/4 methods


def keep(cols, df, label):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        print(f"  [{label}] not found and skipped: {miss}")
    return [c for c in cols if c in df.columns]


def cv_eval(df, cols, cont_names, model, seed=42):
    X = df[cols].to_numpy(float); y = df["y"].to_numpy(int)
    cont = [j for j, c in enumerate(cols) if c in cont_names]
    acc, auc = [], []
    for tr, te in RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=seed).split(X, y):
        a, b = nc.impute(X[tr], X[te], cont)
        m = a.mean(0); s = a.std(0); s[s == 0] = 1          # all columns scaled (linear models)
        a = (a - m) / s; b = (b - m) / s
        clf = model().fit(a, y[tr])
        acc.append(accuracy_score(y[te], clf.predict(b))); auc.append(roc_auc_score(y[te], clf.decision_function(b)))
    return np.array(acc), np.array(auc), len(tr), len(te)


def lr_test(d, f):
    z = lambda s: (s - s.mean()) / s.std()
    base = d[RATINGS].apply(z); full = base.copy(); full[f] = z(d[f])
    m0 = sm.Logit(d["y"], sm.add_constant(base)).fit(disp=0)
    m1 = sm.Logit(d["y"], sm.add_constant(full)).fit(disp=0)
    return (np.exp(m1.params[f]), np.exp(m1.conf_int().loc[f]).tolist(),
            stats.chi2.sf(2 * (m1.llf - m0.llf), 1), len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--continuous", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, y, feats, cont = nc.load(a.data, a.continuous)
    df = pd.DataFrame(X, columns=feats); df["y"] = y
    cont_names = {feats[j] for j in cont}
    print(f"{len(y)} patients ({y.sum()} high responders), {len(feats)} features")

    R = keep(RATINGS, df, "ratings"); S = keep(SYMPTOM_ITEMS, df, "symptoms")
    I = keep(IMMUNE, df, "immune"); L = keep(ROUTINE, df, "routine"); Se = keep(SEROLOGY, df, "serology")
    C = keep(CORE_LAB_ALT, df, "core lab")
    families = {
        "Symptom ratings (4)": R,
        "All self-reported symptoms": R + S,
        "Immunological": I,
        "Routine laboratory": L,
        "All laboratory (immune + routine)": I + L,
        "Serology": Se,
        "Ratings + CD8%": R + ["CD8%"],
        "Ratings + core laboratory": R + C,
        "Ratings + all laboratory": R + I + L,
        "All symptoms + all laboratory": R + S + I + L,
    }
    models = {"Logistic (L2, C=1)": lambda: LogisticRegression(C=1.0, max_iter=5000),
              "Linear SVM (C=1)": lambda: SVC(kernel="linear", C=1.0)}
    rows, folds = [], {}
    for mname, mk in models.items():
        for fname, cols in families.items():
            acc, auc, ntr, nte = cv_eval(df, cols, cont_names, mk)
            folds[(mname, fname)] = auc
            ma, la, ha, _ = nc.corrected_ttest(acc, ntr, nte); mu, lu, hu, _ = nc.corrected_ttest(auc, ntr, nte)
            rows.append(dict(model=mname, family=fname, n_features=len(cols),
                             accuracy=ma, acc_ci_lo=la, acc_ci_hi=ha, auc=mu, auc_ci_lo=lu, auc_ci_hi=hu))
    fam = pd.DataFrame(rows); fam.to_csv(out / "A_feature_families.csv", index=False)
    comps = []
    for mname in models:
        for x, ref in [("Ratings + CD8%", "Symptom ratings (4)"), ("Ratings + core laboratory", "Symptom ratings (4)"),
                       ("Ratings + all laboratory", "Symptom ratings (4)"),
                       ("All symptoms + all laboratory", "All self-reported symptoms"),
                       ("All laboratory (immune + routine)", "Symptom ratings (4)")]:
            d, lo, hi, p = nc.corrected_ttest(folds[(mname, x)] - folds[(mname, ref)], ntr, nte)
            comps.append(dict(model=mname, comparison=f"{x} minus {ref}", delta_auc=d, ci_lo=lo, ci_hi=hi, p=p))
    comps = pd.DataFrame(comps); comps.to_csv(out / "A_incremental_auc.csv", index=False)

    brows = []
    for f in keep([c for c in STABLE22 if c not in RATINGS] + [c for c in CORE_LAB_ALT if c not in STABLE22], df, "B"):
        d_imp = df[R + [f, "y"]].copy(); d_imp = d_imp.fillna(d_imp.median())
        if d_imp[f].std() == 0:
            continue
        or_i, ci_i, p_i, _ = lr_test(d_imp, f)
        d_cc = df[R + [f, "y"]].dropna()
        try:
            or_c, _, p_c, n_c = lr_test(d_cc, f)
        except Exception:
            or_c, p_c, n_c = np.nan, np.nan, len(d_cc)
        dz = d_imp.copy(); dz[f] = (dz[f] - dz[f].mean()) / dz[f].std()
        mu = sm.Logit(dz["y"], sm.add_constant(dz[[f]])).fit(disp=0)
        brows.append(dict(feature=f, in_stable_set=f in STABLE22, missing_pct=df[f].isna().mean() * 100,
                          OR_unadjusted_per_SD=np.exp(mu.params[f]), p_unadjusted=mu.pvalues[f],
                          OR_adjusted_per_SD=or_i, OR_lo=ci_i[0], OR_hi=ci_i[1], p_LR_adjusted=p_i,
                          OR_adjusted_complete_case=or_c, p_LR_adjusted_complete_case=p_c, n_complete_case=n_c))
    b = pd.DataFrame(brows)
    b["q_LR_adjusted"] = multipletests(b.p_LR_adjusted, method="fdr_bh")[1]
    b.to_csv(out / "B_incremental_over_baseline_severity.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n(A) Feature families (no selection):")
    print(fam[["model", "family", "n_features", "accuracy", "auc", "auc_ci_lo", "auc_ci_hi"]].round(3).to_string(index=False))
    print("\n(A) Incremental AUC:"); print(comps.round(4).to_string(index=False))
    print("\n(B) Each feature added to the 4 baseline ratings:")
    print(b[["feature", "missing_pct", "OR_unadjusted_per_SD", "p_unadjusted", "OR_adjusted_per_SD",
             "p_LR_adjusted", "q_LR_adjusted"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
