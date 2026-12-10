# Data dictionary: `dataset/dataset.csv`

141 patients (71 high responders, 70 non-responders) × 166 named columns, plus a first, unnamed column that is the row index of the patient in the full 301-patient cohort (no identifier).
**Baseline feature** columns (149) are the candidate predictors; **outcome** columns are derived from the follow-up (T2) ratings and are never used as predictors.
Missing values are empty cells. Missing (%) is computed in these 141 patients.

| Column | Description | Group | Role | Type | Missing |
|---|---|---|---|---|---|
| `age` | Patient age at baseline | Demographics and disease history | Baseline feature | continuous | 1% |
| `gender` | Patient sex | Demographics and disease history | Baseline feature | binary | 0% |
| `Q1_Residence_Ireland` | Residence in Ireland | Demographics and disease history | Baseline feature | binary | 0% |
| `Q2_residence_outside_Ireland` | Residence outside Ireland | Demographics and disease history | Baseline feature | binary | 0% |
| `Q3_Outdoor_hobbies` | Outdoor hobbies (tick exposure risk) | Demographics and disease history | Baseline feature | binary | 6% |
| `Q4_Chronic_previous` | Previous chronic conditions | Demographics and disease history | Baseline feature | binary | 3% |
| `Q5_tick_bite` | History of tick bite | Demographics and disease history | Baseline feature | binary | 0% |
| `Q6_tick_bite_when` | Time of tick bite | Demographics and disease history | Baseline feature | continuous | 53% |
| `Q9_GP` | GP consultations | Healthcare access and satisfaction | Baseline feature | binary | 9% |
| `Q9a_GP_satisfaction` | GP satisfaction rating | Healthcare access and satisfaction | Baseline feature | binary | 22% |
| `Q10_Consultant` | Specialist consultations | Healthcare access and satisfaction | Baseline feature | binary | 9% |
| `Q10a_consultant_satisfaction` | Consultant satisfaction rating | Healthcare access and satisfaction | Baseline feature | binary | 26% |
| `Q11_Number_doc` | Number of doctors consulted | Healthcare access and satisfaction | Baseline feature | continuous | 6% |
| `Q12_trt_care_rate` | Treatment and care rating | Healthcare access and satisfaction | Baseline feature | ordinal/categorical | 8% |
| `Working` | Currently working | Employment status | Baseline feature | binary | 0% |
| `Sick Leave` | On sick leave | Employment status | Baseline feature | binary | 0% |
| `Retired` | Retired | Employment status | Baseline feature | binary | 0% |
| `Caring res` | Caring responsibilities | Employment status | Baseline feature | binary | 0% |
| `Unemplo` | Unemployed | Employment status | Baseline feature | binary | 0% |
| `Other_empl` | Other employment status | Employment status | Baseline feature | binary | 0% |
| `Q14_Impact_symp_employment` | Impact of symptoms on employment | Employment status | Baseline feature | binary | 4% |
| `Q15 Bulls Eye` | Bull's eye rash | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 26% |
| `Q16. Rash` | Rash | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 17% |
| `Q17. Sweats` | Sweats | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 1% |
| `Q18 Sore throat` | Sore throat | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 1% |
| `Q19. Headac` | Headache | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 4% |
| `Q20. Swglands` | Swollen glands | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 32% |
| `Q21. Sev Fat` | Severe fatigue | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 0% |
| `T0_severe_fatigue_rate` | Fatigue severity — burden scale (lower = better) | Baseline symptom severity scores (1–10 numeric rating scales) | Baseline feature | ordinal/categorical | 4% |
| `T0_symp_today_rate` | Overall symptom severity — well-being scale (higher = better) | Baseline symptom severity scores (1–10 numeric rating scales) | Baseline feature | ordinal/categorical | 1% |
| `Q24. Chest P.` | Chest pain | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 1% |
| `Q25. ShortB` | Shortness of breath | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 0% |
| `Q26. Palpit` | Palpitations | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 0% |
| `Q27. Lighthead.` | Lightheadedness | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 0% |
| `Q28. JointP` | Joint pain | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 0% |
| `Q29.Moving` | Pain on moving | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 3% |
| `Q30. Intensity` | Pain intensity | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 6% |
| `Q31. JointSw` | Joint swelling | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 2% |
| `Q32. MuscW.le` | Muscle weakness | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 0% |
| `Q33.MuscP` | Muscle pain | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 1% |
| `T0_muscle_pain_rate` | Muscle pain severity — burden scale (lower = better) | Baseline symptom severity scores (1–10 numeric rating scales) | Baseline feature | ordinal/categorical | 1% |
| `Q35Facial` | Facial symptoms | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 1% |
| `Q36ArmHan` | Arm/hand symptoms | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 0% |
| `Q37Numbn` | Numbness | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 0% |
| `Q38Concen` | Concentration difficulties | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 0% |
| `Q39Sleep` | Sleep disturbance | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 0% |
| `Q40Vision` | Vision problems | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 1% |
| `Q41. Neck` | Neck stiffness | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 1% |
| `Q42Tinnit` | Tinnitus | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 1% |
| `Q43Person` | Personality changes | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 3% |
| `Q44Mood` | Mood changes | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 1% |
| `T0_mood_rate` | Mood severity — well-being scale (higher = better) | Baseline symptom severity scores (1–10 numeric rating scales) | Baseline feature | ordinal/categorical | 4% |
| `Q46Anger` | Anger | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 1% |
| `Q47Anxiety` | Anxiety | Baseline symptom burden (binary presence/absence) | Baseline feature | binary | 1% |
| `Q48_blood_analysis` | Blood analysis performed | Treatment history | Baseline feature | binary | 0% |
| `Q50_antibiotic` | Prior antibiotic use | Treatment history | Baseline feature | binary | 4% |
| `Q52_antib_duration` | Prior antibiotic duration | Treatment history | Baseline feature | continuous | 55% |
| `Q53_antib_symp_improv` | Symptom improvement with prior antibiotics | Treatment history | Baseline feature | binary | 52% |
| `Q54_alternative_trt` | Alternative treatments used | Treatment history | Baseline feature | binary | 8% |
| `Q55_alternative_trt_success` | Success of alternative treatments | Treatment history | Baseline feature | binary | 50% |
| `b.burg+afz+gar.IgG` | *Borrelia burgdorferi* s.l. IgG | Serological profile (TICKPLEX® ELISA) | Baseline feature | binary | 23% |
| `b.burg+afz+gar+IgM` | *Borrelia burgdorferi* s.l. IgM |  | Baseline feature | binary | 22% |
| `B.Burg Round Body IgG` | *B. burgdorferi* round body IgG | Serological profile (TICKPLEX® ELISA) | Baseline feature | binary | 26% |
| `B.Burg Round body IgM` | *B. burgdorferi* round body IgM |  | Baseline feature | binary | 26% |
| `BaB M IgG` | *Babesia microti* IgG | Serological profile (TICKPLEX® ELISA) | Baseline feature | binary | 46% |
| `BaB M IgM` | *Babesia microti* IgM |  | Baseline feature | binary | 46% |
| `Bart H IgG` | *Bartonella henselae* IgG | Serological profile (TICKPLEX® ELISA) | Baseline feature | binary | 45% |
| `Bart H IgM` | *Bartonella henselae* IgM |  | Baseline feature | binary | 46% |
| `Ehrl C IgG` | *Ehrlichia chaffeensis* IgG | Serological profile (TICKPLEX® ELISA) | Baseline feature | binary | 46% |
| `Ehrl IgM` | *Ehrlichia chaffeensis* IgM |  | Baseline feature | binary | 47% |
| `Rick Ak IgG` | *Rickettsia akari* IgG | Serological profile (TICKPLEX® ELISA) | Baseline feature | binary | 46% |
| `Rick Ak IgM` | *Rickettsia akari* IgM |  | Baseline feature | binary | 46% |
| `Coxs IgG` | Coxsackievirus IgG | Serological profile (TICKPLEX® ELISA) | Baseline feature | binary | 43% |
| `Coxs IgM` | Coxsackievirus IgM |  | Baseline feature | binary | 46% |
| `Epst B IgG` | Epstein–Barr virus IgG | Serological profile (TICKPLEX® ELISA) | Baseline feature | binary | 45% |
| `Epst B IgM` | Epstein–Barr virus IgM |  | Baseline feature | binary | 45% |
| `Hum Par IgG` | Human parvovirus IgG | Serological profile (TICKPLEX® ELISA) | Baseline feature | binary | 46% |
| `Hum Par IgM` | Human parvovirus IgM |  | Baseline feature | binary | 45% |
| `Mycop Pneu IgG` | *Mycoplasma pneumoniae* IgG | Serological profile (TICKPLEX® ELISA) | Baseline feature | binary | 42% |
| `Mycop Pneu IgM` | *Mycoplasma pneumoniae* IgM |  | Baseline feature | binary | 47% |
| `BB Full Anti` | *Borrelia* ELISPOT, full antigen | Serological profile (TICKPLEX® ELISA) | Baseline feature | binary | 58% |
| `BB Osp Mix` | *Borrelia* ELISPOT, Osp mix |  | Baseline feature | binary | 60% |
| `BBLFA` | *Borrelia* ELISPOT, LFA |  | Baseline feature | binary | 60% |
| `NVRLIgG` | Reference-laboratory (NVRL) IgG |  | Baseline feature | binary | 34% |
| `CD3%` | T lymphocyte percentage | Immunological markers | Baseline feature | continuous | 3% |
| `CD3Total` | Total T lymphocyte count | Immunological markers | Baseline feature | continuous | 3% |
| `CD8%` | Cytotoxic T cell percentage | Immunological markers | Baseline feature | continuous | 3% |
| `CD8-Suppr` | CD8 suppressor count | Immunological markers | Baseline feature | continuous | 3% |
| `CD4%` | Helper T cell percentage | Immunological markers | Baseline feature | continuous | 4% |
| `CD4-Helper` | CD4+ Helper T cell count | Immunological markers | Baseline feature | continuous | 3% |
| `CD19Bcell` | B cell count | Immunological markers | Baseline feature | continuous | 6% |
| `CD19%` | B cell percentage | Immunological markers | Baseline feature | continuous | 6% |
| `H/SRATIO` | Helper/suppressor ratio | Immunological markers | Baseline feature | continuous | 4% |
| `CD57+NKCELLS` | CD57+ NK cell count | Immunological markers | Baseline feature | continuous | 54% |
| `IgG` | Immunoglobulin G | Immunological markers | Baseline feature | continuous | 6% |
| `IgA` | Immunoglobulin A | Immunological markers | Baseline feature | continuous | 7% |
| `IgM` | Immunoglobulin M | Immunological markers | Baseline feature | continuous | 6% |
| `HgB` | Haemoglobin | Routine haematology and biochemistry | Baseline feature | continuous | 0% |
| `Platelets` | Platelet count | Routine haematology and biochemistry | Baseline feature | continuous | 0% |
| `neutrophils` | Neutrophil count | Routine haematology and biochemistry | Baseline feature | continuous | 0% |
| `Lymphocytes` | Lymphocyte count | Routine haematology and biochemistry | Baseline feature | continuous | 0% |
| `WCC` | White cell count | Routine haematology and biochemistry | Baseline feature | continuous | 0% |
| `RF` | Rheumatoid factor | Routine haematology and biochemistry | Baseline feature | continuous | 13% |
| `CRP` | C-reactive protein | Routine haematology and biochemistry | Baseline feature | continuous | 1% |
| `Iron` | Serum iron | Routine haematology and biochemistry | Baseline feature | continuous | 0% |
| `Transf` | Transferrin | Routine haematology and biochemistry | Baseline feature | continuous | 0% |
| `%transsat` | Transferrin saturation | Routine haematology and biochemistry | Baseline feature | continuous | 1% |
| `Ferritin` | Serum ferritin | Routine haematology and biochemistry | Baseline feature | continuous | 4% |
| `Folate` | Serum folate | Routine haematology and biochemistry | Baseline feature | continuous | 4% |
| `CK` | Creatine kinase | Routine haematology and biochemistry | Baseline feature | continuous | 1% |
| `FT4` | Free thyroxine | Routine haematology and biochemistry | Baseline feature | continuous | 3% |
| `TSH` | Thyroid-stimulating hormone | Routine haematology and biochemistry | Baseline feature | continuous | 3% |
| `Cefuroxime_dose` | Cefuroxime dose | Treatment doses (study regimen) | Baseline feature | binary | 15% |
| `Rifampicin_dose` | Rifampicin dose | Treatment doses (study regimen) | Baseline feature | binary | 1% |
| `Lymecyclin_dose` | Lymecycline dose | Treatment doses (study regimen) | Baseline feature | ordinal/categorical | 11% |
| `LDN_dose` | Low-dose naltrexone dose | Treatment doses (study regimen) | Baseline feature | ordinal/categorical | 7% |
| `Melatonin_dose` | Melatonin dose | Treatment doses (study regimen) | Baseline feature | ordinal/categorical | 62% |
| `T2_symp_today_rate` | Overall symptom severity at T2 | Outcome variables (T2 follow-up — not used as baseline features) | Outcome (not a predictor) | ordinal/categorical | 1% |
| `T2_muscle_pain_rate` | Muscle pain severity at T2 | Outcome variables (T2 follow-up — not used as baseline features) | Outcome (not a predictor) | ordinal/categorical | 1% |
| `T2_severe_fatigue_rate` | Fatigue severity at T2 | Outcome variables (T2 follow-up — not used as baseline features) | Outcome (not a predictor) | ordinal/categorical | 0% |
| `T2_mood_rate` | Mood severity at T2 | Outcome variables (T2 follow-up — not used as baseline features) | Outcome (not a predictor) | ordinal/categorical | 0% |
| `skin_symp` | Any skin symptom present (0/1) | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 8% |
| `num_skin_symp` | Number of skin symptoms present | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 8% |
| `general_wellbeing_symp` | Any general well-being symptom present (0/1) | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 0% |
| `num_general_wellbeing_symp` | Number of general well-being symptoms present | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 0% |
| `cardiac_symp` | Any cardiac symptom present (0/1) | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 0% |
| `num_cardiac_symp` | Number of cardiac symptoms present | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 0% |
| `rheumatological_symp` | Any rheumatological symptom present (0/1) | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 0% |
| `num_rheumatological_symp` | Number of rheumatological symptoms present | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 0% |
| `neurological_symp` | Any neurological symptom present (0/1) | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 0% |
| `num_neurological_symp` | Number of neurological symptoms present | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 0% |
| `psychological_symp` | Any psychological symptom present (0/1) | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 1% |
| `num_psychological_symp` | Number of psychological symptoms present | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 1% |
| `num_total_symptoms` | Total number of symptoms across the six domains | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | continuous | 0% |
| `borrelia_elispot` | Any positive *Borrelia* ELISPOT | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 57% |
| `num_borrelia_elispot_pos` | Number of positive *Borrelia* ELISPOT antigens | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 57% |
| `IgG_total` | Number of positive IgG serology tests | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 18% |
| `IgM_total` | Number of positive IgM serology tests | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 21% |
| `sero_tested_count` | Number of serology tests performed | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | continuous | 0% |
| `num_positive_markers` | Number of positive serology tests (IgG + IgM) | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | continuous | 18% |
| `cluster_bburg` | Positive IgG + IgM tests for *B. burgdorferi* | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 21% |
| `cluster_babesia` | Positive IgG + IgM tests for *Babesia* | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 46% |
| `cluster_bartonella` | Positive IgG + IgM tests for *Bartonella* | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 45% |
| `cluster_ehrlichia` | Positive IgG + IgM tests for *Ehrlichia* | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 46% |
| `cluster_rickettsia` | Positive IgG + IgM tests for *Rickettsia* | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 46% |
| `cluster_coxsackie` | Positive IgG + IgM tests for Coxsackievirus | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 43% |
| `cluster_ebv` | Positive IgG + IgM tests for Epstein–Barr virus | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 45% |
| `cluster_parvo` | Positive IgG + IgM tests for Parvovirus | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 45% |
| `cluster_mycoplasma` | Positive IgG + IgM tests for *Mycoplasma* | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 42% |
| `blood_G` | Blood tests performed in Germany (one-hot from Q49) | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 0% |
| `blood_UK` | Blood tests performed in the UK (one-hot from Q49) | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 0% |
| `blood_USA` | Blood tests performed in the USA (one-hot from Q49) | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | binary | 0% |
| `num_antibiotics_administered` | Number of study antibiotics with a recorded dose | Engineered (01_feature_engineering_pipeline.ipynb) | Baseline feature | ordinal/categorical | 0% |
| `diff_severe_fatigue_rate` | T2 − T0 change, fatigue |  | Outcome (not a predictor) | continuous | 4% |
| `diff_muscle_pain_rate` | T2 − T0 change, muscle pain |  | Outcome (not a predictor) | continuous | 1% |
| `diff_symp_today_rate` | T2 − T0 change, overall symptoms |  | Outcome (not a predictor) | continuous | 2% |
| `diff_mood_rate` | T2 − T0 change, mood |  | Outcome (not a predictor) | continuous | 4% |
| `z_severe_fatigue_rate` | Direction-adjusted z-scored change, fatigue |  | Outcome (not a predictor) | continuous | 4% |
| `z_muscle_pain_rate` | Direction-adjusted z-scored change, muscle pain |  | Outcome (not a predictor) | continuous | 1% |
| `z_symp_today_rate` | Direction-adjusted z-scored change, overall symptoms |  | Outcome (not a predictor) | continuous | 2% |
| `z_mood_rate` | Direction-adjusted z-scored change, mood |  | Outcome (not a predictor) | continuous | 4% |
| `composite_z` | Composite improvement score (mean of the domain z-scores) |  | Outcome (not a predictor) | continuous | 0% |
| `n_domains_available` | Number of domains with T0 and T2 ratings |  | Outcome (not a predictor) | binary | 0% |
| `percentile_rank` | Percentile rank of the composite score in the 211 scored patients |  | Outcome (not a predictor) | continuous | 0% |
| `outcome_class` | Response tertile (high / non) |  | Outcome (not a predictor) | categorical | 0% |
| `y` | Label: 1 = high responder, 0 = non-responder |  | Outcome (not a predictor) | binary | 0% |

Constant in these 141 patients (not testable in univariate analyses): `general_wellbeing_symp`, `blood_USA`.
