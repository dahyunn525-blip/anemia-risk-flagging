# Anemia Risk Flagging Across Korean and US National Health Surveys

Analysis code for the study "Cross-National Transportability of Machine Learning for Opportunistic Anemia Risk Flagging: Development and External Validation in Korean and US National Health Survey Adults".

Prediction models for prevalent anemia (World Health Organization hemoglobin cutoffs) were developed in the Korea National Health and Nutrition Examination Survey (KNHANES) 2013-2020, temporally validated in KNHANES 2021-2023, and externally validated in the US National Health and Nutrition Examination Survey (NHANES) 2011-2018 and 2021-2023.

- Tier A: 20 nonlaboratory predictors.
- Tier B: Tier A plus 9 routine biochemistry tests in fasting participants.
- Six algorithms (logistic regression with restricted cubic splines as the reference, elastic net, random forest, XGBoost, LightGBM, and a multilayer perceptron) were compared by 5 × 5 nested cross-validation with multiple imputation by chained equations inside every training fold.

## Data

No participant-level data are included in this repository.

- KNHANES raw data are available from the Korea Disease Control and Prevention Agency after registration.
- NHANES public-use files are available from the National Center for Health Statistics.

The code expects the raw files in a `data` folder next to (one level above) the code folder:

```
<project>/
├── data/
│   ├── knhanes/HN13_ALL(SAS)/hn13_all.sas7bdat ... HN23_ALL(SAS)/hn23_all.sas7bdat
│   └── nhanes/*.xpt          (for example DEMO_L.xpt, CBC_L.xpt, ALQ_L.xpt)
└── <this repository>/
```

Processed cohorts (`data/`), fitted models (`runs/`), and results (`results/`) are written inside the code folder and are excluded by `.gitignore`.

## Environment

- Python 3.13.12; package versions are listed in `requirements.txt` (`pip install -r requirements.txt`).
- Figures use the Times New Roman font when it is installed.

## Run order

| Step | Command | Output |
|---|---|---|
| 1. Harmonize both surveys and build cohorts | `python 01_preprocess.py` | `data/` |
| 2. Train 3 analysis arms, nested cross-validation, prediction, evaluation | `python run_all.py [n_jobs]` | `runs/`, `results/` |
| 3. Parsimonious model | `python parsimony.py all` | `results/parsimony_*` |
| 4. Sensitivity analyses and 3-level risk categories | `python sensitivity.py`; `python risk_levels.py` | `results/sensitivity/`, `results/risk_levels/` |
| 5. Additional checks and survey-change analyses | `python review_analyses.py`; `python review2_analyses.py`; `python recode_sex_menopause.py`; `python review3_analyses.py` | `results/review*/` |
| 6. Post hoc analyses | see below | `results/review4/` to `results/review7/` |
| 7. Tables and figures | `python manuscript_outputs.py`; `python manuscript_outputs2.py`; `python figures_v2.py` | `results/manuscript/` |

Post hoc analyses (step 6):

```
python -c "import sys, review4_posthoc as r; sys.argv = ['review4_posthoc.py', 'prep', 'e1', 'e2', 'e3', 'e5', 'e7', 's1', 's2', 's3', 's4']; r.main()"
python review5_posthoc.py r4_efficiency r5_temporal_recal r6_design_auc r7_recal_subgroups r9_own_imputation r13_bodysize r15_hk
python review6_subgroup_dca.py
python review7_severity.py
```

`review4_posthoc.py` is started through `python -c` because the parallel workers need the module to be importable by name.

The runs resume from saved checkpoints when interrupted.

## Main files

| File | Content |
|---|---|
| `01_preprocess.py` | Variable harmonization, eligibility, and cohort construction for both surveys |
| `pipeline.py` | Training, nested cross-validation, tuning (Optuna), model selection, and prediction |
| `mice_engine.py` | Multiple imputation by chained equations fitted within training folds and applied frozen to validation data |
| `models.py` | Candidate algorithms and preprocessing |
| `nested_cv.py`, `evaluate.py` | Internal, temporal, and external validation measures (discrimination, calibration, decision curves, subgroups, survey-weighted estimates) |
| `parsimony.py`, `sensitivity.py`, `risk_levels.py` | Parsimonious model, sensitivity analyses, and risk categories |
| `review*_*.py`, `recode_sex_menopause.py` | Additional and post hoc analyses reported in the manuscript and Multimedia Appendix 1 |
| `manuscript_outputs*.py`, `figures_v2.py`, `fig_style.py` | Tables and figures |

The intercepts, coefficients, and spline knots of the final models are provided in Multimedia Appendix 4 of the article.

## License

The code is released under the MIT License (see `LICENSE`).
