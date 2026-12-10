#!/usr/bin/env bash
# Nested cross-validation and baseline-severity analyses (scripts 10-15), in order.
# Run from src/ after 03_prepare_data.py:
#     bash run_additional_analyses.sh quick   # steps 1-5: minutes
#     bash run_additional_analyses.sh         # all steps, including nested CV (steps 6-7: many hours)
# Steps 3-4 need dataset/df_ready.pkl (all 301 patients, output of 01_feature_engineering_pipeline.ipynb);
# they are skipped if the file is not present.
set -euo pipefail

DATA=../data                          # output of 03_prepare_data.py
RAW=../dataset/df_ready.pkl           # 301 patients (input of 02_outcome_classification.py)
RUN=../results/nested_cv_full         # output folder of 10_nested_cv.py
OUT=../results/additional
N_JOBS=${N_JOBS:--1}                  # parallel processes for scripts 10 and 13 (-1 = all cores)
CONT_ARG=()
[ -f ../dataset/continuous_cols.txt ] && CONT_ARG=(--continuous ../dataset/continuous_cols.txt)
mkdir -p "$OUT"

# one thread per process for numerical libraries (avoids oversubscription with joblib)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

echo "== 1/7 Univariate tests with FDR over all candidate features (Section 3.5, Figure 5)"
python 14_univariate_all_features.py --data "$DATA" ${CONT_ARG[@]+"${CONT_ARG[@]}"} --out "$OUT/univariate_all"

echo "== 2/7 Feature families and incremental value over baseline severity (Tables S18-S20)"
python 11_symptom_vs_lab.py --data "$DATA" ${CONT_ARG[@]+"${CONT_ARG[@]}"} --out "$OUT/symptom_vs_lab"

if [ -f "$RAW" ]; then
  echo "== 3/7 Full cohort: regression to the mean, baseline-adjusted outcome, middle tertile (Table S17, Section S18)"
  python 12_outcome_sensitivity.py --raw "$RAW" --feature_names "$DATA/feature_names.csv" \
      --out "$OUT/outcome_sensitivity"
  echo "== 4/7 Feature families on the baseline-adjusted outcome"
  python 11_symptom_vs_lab.py --data "$OUT/outcome_sensitivity/dataset_residualised.csv" \
      ${CONT_ARG[@]+"${CONT_ARG[@]}"} --out "$OUT/symptom_vs_lab_residualised"
else
  echo "== 3-4/7 skipped: $RAW not found (needs the 301-patient dataset)"
fi

echo "== 5/7 Selection-bias simulation (Section S15)"
python 15_selection_bias_simulation.py | tee "$OUT/selection_bias_simulation.txt"

[ "${1:-}" = "quick" ] && { echo "Quick analyses done. Results in $OUT"; exit 0; }

echo "== 6/7 Nested CV: Vendrow consensus, LASSO, full set, random subsets (long; resumes if interrupted)"
python 10_nested_cv.py --data "$DATA" ${CONT_ARG[@]+"${CONT_ARG[@]}"} --out "$RUN" --n_random 100 --n_jobs "$N_JOBS"

echo "== 7/7 Nested CV: Elastic Net, Random Forest, combined consensus + nested ROC (long; resumes if interrupted)"
python 13_nested_alt_methods.py --run_dir "$RUN" --n_jobs "$N_JOBS"

echo "Done. Results in $OUT and $RUN/all_methods"
