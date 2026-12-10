# Baseline predictors of treatment response in tick-borne illness: a stability-aware machine learning analysis

**Teresa Ciavattini, Marc Shawky, Séverine Padiolleau-Lefèvre, Florian De Vuyst, Gordana Avramovic, John Shearer Lambert**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25067861.svg)](https://doi.org/10.5281/zenodo.25067861)

Code and anonymised data for the article *Baseline predictors of treatment response in tick-borne illness: a stability-aware machine learning analysis*. Version 2.0 is the current version of the code; version 1.0 is the earlier release.

---

## Summary

We analysed baseline clinical and laboratory data from 301 patients with Lyme disease and tick-borne infections treated at a tertiary referral centre. Treatment response was quantified with a composite score across four symptom domains (fatigue, muscle pain, overall symptoms, mood), and patients were stratified into high responders (n = 71) and non-responders (n = 70) by extreme tertiles.

A resampling-based framework evaluated 149 baseline features across five scoring criteria, 100 data partitions and four selection approaches, and estimated classification performance with **nested cross-validation** (feature selection repeated inside every training fold).

Main findings:

- **Selection was reproducible.** 22 features were selected in ≥ 70% of iterations (Nogueira stability index 0.70).
- **Discrimination was modest.** Under nested cross-validation the selected features reached an AUC of 0.59–0.63, no better than the four baseline symptom ratings alone (AUC 0.73–0.74 without data-driven selection). Selecting features on all patients before cross-validation inflated AUC by up to 0.22.
- **Laboratory variables added nothing.** High responders had worse baseline symptoms in all four domains. After adjustment for baseline severity, no other feature, including CD8+ T cells, added predictive value.
- **The apparent predictors reflect baseline severity,** consistent with regression to the mean.

![Study workflow (Figure 1)](figures/main/Figure1_workflow.png)

---

## Repository structure

```
.
├── dataset/
│   ├── dataset.csv             # anonymised data, 141 analysed patients (see Data)
│   ├── DATA_DICTIONARY.md      # description, type and missingness of every column
│   └── continuous_cols.txt     # continuous features (used for imputation and scaling)
├── src/                        # all analysis and figure scripts (run from this folder)
├── figures/                    # final figures of the article: main/ (Figures 1–5), supplementary/ (Figures S1–S7)
├── requirements.txt            # pinned Python dependencies
├── environment.yml             # conda environment (installs requirements.txt)
├── CITATION.cff                # citation metadata
├── LICENSE                     # MIT licence (code)
└── LICENSE-data                # CC BY-SA 4.0 licence (data)
```

Folders created when the scripts run (not tracked): `data/` (model-ready matrix from `03_prepare_data.py`), `results/` and `src/figures/`.

---

## Data

`dataset/dataset.csv` contains the **141 analysed patients** (71 high responders, 70 non-responders): the 149 baseline candidate features, the follow-up (T2) ratings, the derived outcome columns and the label `y` (1 = high responder, 0 = non-responder). Every column is described in [`dataset/DATA_DICTIONARY.md`](dataset/DATA_DICTIONARY.md). The data are anonymised and contain no direct identifiers.

The full 301-patient file (`dataset/df_ready.pkl`, produced by the feature-engineering notebook) is needed only for:
- steps 1–2 of the pipeline (outcome definition and tertile stratification);
- `included_excluded.py` (Supplementary Table S15);
- `12_outcome_sensitivity.py` (regression to the mean, baseline-adjusted outcome, middle tertile);
- `figS7_middle_responders.py`.

All other analyses can be reproduced from `dataset/dataset.csv`.

---

## Installation

```bash
git clone https://github.com/tciavattini/Stable-MultiMethod-Features-TBI.git
cd Stable-MultiMethod-Features-TBI
python3.10 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

or, with conda: `conda env create -f environment.yml && conda activate Stable-MultiMethod-Features-TBI`.

Python 3.10 is required. All scripts are run **from the `src/` folder**.

---

## Quick start from the public dataset

```bash
cd src
python 00_load_public_dataset.py           # dataset/dataset.csv -> results/patient_classification/df_binary_percentile.pkl
python 03_prepare_data.py                  # -> data/dataset.csv, labels.csv, feature_names.csv
bash run_additional_analyses.sh quick      # univariate tests, feature families, simulation (minutes)
```

---

## Full pipeline

| Order | Script | What it does | Run time |
|---|---|---|---|
| 1 | `01_feature_engineering_pipeline.ipynb` | Recoding, symptom-domain and serology features, exclusion of post-baseline variables → 149 baseline features (301 patients) | seconds |
| 2 | `02_outcome_classification.py` | Composite improvement score across four domains; tertile stratification (71 / 70 / 70) | seconds |
| 0 | `00_load_public_dataset.py` | **Alternative to steps 1–2:** rebuilds the step-2 output from `dataset/dataset.csv` | seconds |
| 3 | `03_prepare_data.py` | Model-ready matrix; checks that no outcome-derived column is a feature | seconds |
| 4 | `sanity_check.py` | Leakage check on the feature names | seconds |
| 5 | `04_stability_top30.py` | Stability analysis: 100 iterations × 10 stratified 80/20 splits, five scoring criteria (linear SVM, k-NN, neural network, linear regression R², information gain), consensus ranking, ≥ 70% selection frequency (the Vendrow consensus). Also runs the fixed-hyperparameter configuration. Calls `cross_validation.py` | hours |
| 6 | `05_multifeature.py` | Classification with features selected on all patients (non-nested; Supplementary Table S16) | minutes |
| 7 | `06_alt_feature_selection.py`, `07_alt_fs_classification.py` | LASSO, Elastic Net, Random Forest and combined consensus under the same resampling scheme | hours |
| 8 | `08_phenotype_analysis.py` | Mann–Whitney U, Cohen's d and CLES for the stable features | seconds |
| 9 | `09_sensitivity_analyses.py` | Stability threshold (50–90%), missingness and hyperparameter sensitivity | minutes |
| 10 | `10_nested_cv.py` | **Nested 10 × 10 cross-validation**: the whole selection procedure (Vendrow consensus, LASSO) repeated inside every outer training fold; full set and random subsets of the same size; Nadeau–Bengio corrected resampled t-test | many hours (resumes if interrupted) |
| 11 | `13_nested_alt_methods.py` | Nested CV for Elastic Net, Random Forest and combined consensus on the same outer folds; nested ROC curves | many hours (resumes if interrupted) |
| 12 | `14_univariate_all_features.py` | Univariate tests with Benjamini–Hochberg FDR across all 147 testable features | seconds |
| 13 | `11_symptom_vs_lab.py` | Pre-specified feature families without data-driven selection; incremental value of each feature over the four baseline ratings (likelihood-ratio tests) | minutes |
| 14 | `12_outcome_sensitivity.py` | Regression to the mean (Oldham's method), baseline-adjusted outcome, middle tertile (needs the 301-patient file) | seconds |
| 15 | `15_selection_bias_simulation.py` | Selection bias on pure-noise data, nested vs non-nested | ~1 minute |

Orders 10–15 can be run together with `bash run_additional_analyses.sh` (add `quick` to skip the two nested-CV runs). Scripts 10 and 13 print progress every 5 minutes and resume from where they stopped if re-launched with the same command. `python 10_nested_cv.py --out ../results/nested_cv_full --status` shows the progress from a second terminal.

All stochastic steps use fixed random seeds.

---

## Where each result comes from

### Main text

| Item | Script | Output |
|---|---|---|
| Table 1 | `baseline_characteristics.py` | `results/baseline_characteristics/` |
| Table 2 | `10_nested_cv.py` + `13_nested_alt_methods.py` | `results/nested_cv_full/all_methods/table3_nested_performance.csv` |
| Figure 1 | schematic diagram (drawn by hand, no script) | `figures/main/Figure1_workflow.png` |
| Figure 2 | flow diagram (drawn by hand); counts from `02_outcome_classification.py` | `figures/main/Figure2_flow_diagram.png` |
| Figure 3 | `fig3_lollipop_stable_features.py` | `src/figures/lollipop_stable_features_bigger.pdf` |
| Figure 4 | `13_nested_alt_methods.py` | `results/nested_cv_full/all_methods/fig4_nested_roc.pdf` |
| Figure 5 | `fig5_violin_phenotype.py` (after `14_univariate_all_features.py`) | `src/figures/figure5_violin_phenotype.pdf` |

### Supplementary Information

| Item | Script |
|---|---|
| Figure S1 | `figS1_rank_stability.py` (main run, `results/stability_analysis`) |
| Figure S2 | `09_sensitivity_analyses.py` (`threshold_sensitivity_plot.pdf`) |
| Figure S3 | `figS3_correlation_heatmap.py` (input from `05_multifeature.py`) |
| Figures S4, S5 | `figS4_S5_nested.py` (input from `13_nested_alt_methods.py`) |
| Figure S6 | `figS6_regression_to_the_mean.py` |
| Figure S7 | `figS7_middle_responders.py --raw ../dataset/df_ready.pkl` |
| Table S7 (stable features) | `04_stability_top30.py` (`stable_top_features.csv`); outer-fold frequencies from `13_nested_alt_methods.py` |
| Table S11 (nested comparisons) | `10_nested_cv.py`, `13_nested_alt_methods.py` (`comparisons_corrected_ttest.csv`) |
| Table S14 (phenotype) | `08_phenotype_analysis.py`, `14_univariate_all_features.py` |
| Table S15 (included vs excluded) | `included_excluded.py` |
| Table S16 (non-nested) | `05_multifeature.py`, `07_alt_fs_classification.py` |
| Table S17 (Oldham) | `12_outcome_sensitivity.py` (`2_regression_to_mean_oldham.csv`) |
| Tables S18–S20 (feature families, ΔAUC, likelihood-ratio tests) | `11_symptom_vs_lab.py` |
| Table S21 (doses) | `14_univariate_all_features.py` + `13_nested_alt_methods.py` |
| Section S15 (simulation) | `15_selection_bias_simulation.py` |
| Supplementary Data 1, sheets A–B | `13_nested_alt_methods.py` |
| Supplementary Data 1, sheets C, E | `11_symptom_vs_lab.py` |
| Supplementary Data 1, sheets D, F | `12_outcome_sensitivity.py` |
| Supplementary Data 1, sheet G | `14_univariate_all_features.py` |

---

## Reproducibility

- Python 3.10.13; numpy 1.26.4, pandas 2.2.2, scipy 1.14.1, scikit-learn 1.7.2, PyTorch 2.5.1 (full list in `requirements.txt`).
- Fixed random seeds for all resampling, model fitting and neural-network training.
- Imputation and standardisation use training-fold statistics only.
- Under nested cross-validation every step that uses the outcome labels (scoring, consensus ranking, stability filter, hyperparameter tuning) is repeated inside each outer training fold.
- `13_nested_alt_methods.py` re-computes LASSO on the same folds as `10_nested_cv.py` and reports the Jaccard agreement between the two runs. The liblinear solver used for LASSO in the nested analysis is not seeded, so LASSO selections can differ slightly between runs (mean Jaccard 0.97 in our runs); Table 2 reports the LASSO results of `13_nested_alt_methods.py`.
- `dataset/continuous_cols.txt` lists the features treated as continuous (median imputation and standardisation; other features use mode imputation); the nested analyses read it automatically.
- The reporting follows TRIPOD+AI (checklist in the Supplementary Information).

---

## Licences

- **Code:** MIT (see `LICENSE`).
- **Data** (`dataset/`): Creative Commons BY-SA 4.0 (see `LICENSE-data`).

---

## Citation

If you use this repository, please cite the article and the archived version of the code:

> Ciavattini T, Shawky M, Padiolleau-Lefèvre S, De Vuyst F, Avramovic G, Lambert JS. *Baseline predictors of treatment response in tick-borne illness: a stability-aware machine learning analysis.*

> Ciavattini T et al. Stable-MultiMethod-Features-TBI, version 2.0. Zenodo. https://doi.org/10.5281/zenodo.25067861

---

## Related work on this cohort

1. Xi D et al. A longitudinal study of a large clinical cohort of patients with Lyme disease and tick-borne co-infections treated with combination antibiotics. *Microorganisms* 11, 2152 (2023). https://doi.org/10.3390/microorganisms11092152
2. Xi D et al. Scrutinizing clinical biomarkers in a large cohort of patients with Lyme disease and other tick-borne infections. *Microorganisms* 12, 380 (2024). https://doi.org/10.3390/microorganisms12020380
3. Garg K et al. Biomarker-based analysis of pain in patients with tick-borne infections before and after antibiotic treatment. *Antibiotics* 13, 693 (2024). https://doi.org/10.3390/antibiotics13080693
4. Vendrow J et al. Feature selection from Lyme disease patient survey using machine learning. *Algorithms* 13, 334 (2020). https://doi.org/10.3390/a13120334

---

## Contact

Questions and problems: please open an issue on GitHub.
