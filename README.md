# Credit Risk Scoring on Home Credit Data

> **On a held-out test set, LightGBM reaches ROC-AUC 0.769 (95% interval 0.761 to 0.777), about 1.3 points above a logistic regression baseline (0.756) on the same features. A validation-selected approval threshold turns this into a simulated profit about 7.7% above the approve-all baseline, under stated illustrative assumptions (not realised bank profit).**

A default-risk model for consumer loans, built from three relational tables with SQL (DuckDB), evaluated on a held-out test set with bootstrap intervals and a stability check across splits, and turned into an approve/reject rule by pricing the cost of each type of error. Everything is in one notebook: [credit_risk_scoring.ipynb](credit_risk_scoring.ipynb).

**Headline result.** On a held-out test set the full LightGBM model reaches ROC-AUC 0.769 (95% interval 0.761 to 0.777), about 1.3 points above the logistic regression baseline on the same features (0.756; interval for the difference 1.0 to 1.7 points) and about one point above LightGBM on application columns alone (0.759). Absolute AUC varies by about plus or minus 0.005 across random splits. Using the model to approve only applicants whose predicted default probability is below a validation-selected 16.5% lowers the default rate among approved loans from 8.07% to 5.51%, a simulated gain of about 7.7% over approving everyone, under illustrative margin and loss assumptions.

## Project structure

```
.
├── credit_risk_scoring.ipynb   # the full analysis, with outputs
├── README.md
├── requirements.txt
└── .gitignore
```

The Kaggle data files are not part of the repository (see below). Place them next to the notebook to run it.

## Problem and business context

A lender earns a margin on loans that are repaid and loses part of the principal on loans that default. The task is to rank applicants by default risk, then choose a cut-off from the economics instead of a default of 0.5.

The data is the Kaggle [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) competition: 307,511 loan applications, of which 8.07% are labelled as having payment difficulties (`TARGET = 1`). At that base rate, accuracy is meaningless (always predicting "no default" scores 91.9%), so models are judged on ROC-AUC and PR-AUC.

## Data source and access

The data comes from the Kaggle competition [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk), provided by Home Credit. **The original datasets are not redistributed in this repository**; they remain subject to the competition's rules and terms of use. To obtain them:

1. Sign in to Kaggle and accept the competition rules on the competition page.
2. Download the data from the competition's Data tab, or with the Kaggle CLI: `kaggle competitions download -c home-credit-default-risk`.
3. Unzip and place `application_train.csv`, `bureau.csv` and `previous_application.csv` in the same folder as the notebook. These are the only three files the notebook reads. (The download also contains `HomeCredit_columns_description.csv`, the data dictionary; it is not needed to run the notebook and is not included here.)

## Data and relational SQL engineering

| Table | Rows | Applicants | Role |
|---|---|---|---|
| `application_train` | 307,511 | 307,511 | current application |
| `bureau` | 1,716,428 | 305,811 | loans reported by other lenders |
| `previous_application` | 1,670,214 | 338,857 | earlier applications at Home Credit |

- The history tables are one-to-many, so each is aggregated to one row per applicant in DuckDB before a `LEFT JOIN`. The final table keeps exactly 307,511 rows (checked with an `assert`), so there is no join fan-out.
- 13 aggregates: bureau loan, active and closed counts, total credit and debt, debt-to-credit ratio, maximum overdue amount, and `bureau_ever_overdue`, a flag for any bureau credit past due at the time of application (despite its name, it is a snapshot at application, based on the Kaggle field `CREDIT_DAY_OVERDUE`, not a full overdue history); previous-application counts, refusal rate and granted-to-requested credit ratio.
- 5 ratios computed from application columns alone: credit/income, annuity/income, credit/goods price, employed years/age, and the mean of the available external scores.
- Data cleaning: `DAYS_EMPLOYED = 365243` (about 1,000 years) marks 55,374 applicants, almost all pensioners. They default less often than the rest (5.4% vs 8.7%), so the value is replaced by `NULL` and kept as a flag, `DAYS_EMPLOYED_ANOM`, instead of being dropped.

## Modelling and ablation results

Stratified 70% train / 15% validation / 15% test split. Preprocessing is fitted on the training set only, and LightGBM stops early (on log loss) on a slice of the training data. The validation set is used to choose the decision threshold; the test set is held out from model fitting and threshold selection and is used for the results below. The logistic regression baseline log-transforms heavy-tailed amounts, one-hot encodes categoricals and uses balanced class weights; both models use the same features. `CODE_GENDER` is excluded (see Limitations).

| Model | Features | ROC-AUC (95% CI) | PR-AUC |
|---|---|---|---|
| Logistic regression | application only | 0.7474 (0.740 to 0.756) | 0.2237 |
| Logistic regression | full | 0.7555 (0.748 to 0.764) | 0.2360 |
| LightGBM | application only | 0.7590 (0.752 to 0.767) | 0.2429 |
| LightGBM | full | **0.7689** (0.761 to 0.777) | **0.2560** |

"Full" adds 18 columns to the application features. Intervals come from 500 paired bootstrap resamples of the test set and cover test-set sampling only. Adding the 18 columns raises ROC-AUC by +0.8 points for the logistic regression (95% interval 0.55 to 1.06) and +1.0 for LightGBM (0.67 to 1.27). LightGBM beats the logistic regression by +1.34 points on the full feature set (1.04 to 1.67).

**Which columns drive the lift.** Each group was added separately to the application features (test ROC-AUC):

| Features | Logistic | LightGBM |
|---|---|---|
| application only | 0.7474 | 0.7590 |
| + 5 ratios | 0.7488 | 0.7594 |
| + 13 bureau / previous-application aggregates | 0.7542 | 0.7676 |
| + both (full) | 0.7555 | 0.7689 |

The aggregates carry the lift: +0.67 points for the logistic regression (95% interval 0.43 to 0.91) and +0.85 for LightGBM (0.59 to 1.12) when added alone. The ratios are small: for LightGBM +0.04 points alone (-0.14 to +0.20), which is not distinguishable from zero; for the logistic regression, which cannot form ratios itself, +0.14 points (0.06 to 0.23), small but positive. `EXT_SOURCE_MEAN` is the top feature by gain, but the ablation shows it adds little AUC beyond the three external scores it averages.

**Stability across splits.** Retraining on five other random splits, the lift from the added columns stays between +0.8 and +1.1 points (mean +0.92 logistic, +1.03 LightGBM, positive every time), while absolute AUC varies by about plus or minus 0.005 (full LightGBM: 0.7633 to 0.7743, mean 0.7689). LightGBM beats the logistic regression on every split when both use the same features.

**Explainability.** SHAP values from LightGBM's built-in `pred_contrib` give direction as well as size: higher external scores lower risk; higher bureau debt ratio, credit-to-goods ratio, annuity and refusal rate raise it. SHAP shows what the model uses, not what causes default. `prev_credit_app_ratio` is predictive but has no obvious mechanism and probably reflects Home Credit's past policy.

## Economic decision layer

LightGBM is trained without class weights, and its probabilities are well calibrated under the reported diagnostics: on the test set the mean prediction is 8.02% against 8.07% observed, the Brier score is 0.0672 against 0.0742 for a constant-rate guess, and the calibration slope is 0.99 (validation) and 0.98 (test). In the 14% to 18% band around the threshold, predicted and observed rates agree (15.8% against 15.9% on validation and 16.2% on test). The balanced logistic regression is not calibrated (it averages 41%), so the decision layer uses LightGBM.

Each applicant is priced by their own loan size (`AMT_CREDIT`), as a simulation under illustrative parameters:

- repaid loan: earns a 10% net margin
- defaulted loan: loses 45% of principal (an illustrative assumed loss given default, not a regulatory value for retail lending; for reference, [Basel Framework CRE32.6](https://www.bis.org/basel_framework/chapter/CRE/32.htm) sets the foundation-IRB supervisory LGD at 45% for senior unsecured claims on sovereigns, banks and other financial institutions and at 40% for other corporates, and retail LGD would be estimated from a lender's own recovery data)
- rejected applicant: zero

For a calibrated model, a loan is worth approving when `p < margin / (margin + LGD)`, a break-even of 18.2% here. Sweeping thresholds on the validation set selects **16.5%**. This is a validation-selected value, not a precisely established optimum: profit is nearly flat around it (on validation, thresholds from 16% to 20% differ by under 0.1M out of about 375M per 10,000 applicants), and re-picking the threshold on 200 bootstrap resamples of the validation set gives a median of 17% with a 5th to 95th percentile range of 15.5% to 21.5%, which contains the 18.2% break-even. The gap between the selected threshold and the break-even reflects sampling variation in an empirical optimisation on a flat curve, not an error in the formula. Applied once to the test set:

| Strategy | Approval rate | Default rate among approved | Simulated gain vs approve-all, per 10,000 applicants (95% CI) |
|---|---|---|---|
| Approve everyone | 100% | 8.07% | 0 |
| Naive 0.5 cut-off | 99.5% | 7.82% | +5.1M (3.9 to 6.3) |
| Reject riskiest 20% | 79.9% | 4.66% | +17.5M (12.0 to 23.4) |
| Validation-selected threshold (16.5%) | 87.6% | 5.51% | **+27.2M** (22.7 to 31.9), about +7.7% |

Approving everyone earns 354.5M in this simulation. Amounts are in the dataset's currency units, not euros, and every figure is a simulated result under illustrative assumptions, not an estimate of any bank's profit. In the sensitivity analysis the selected threshold moves down as the lender becomes more risk-averse: 14.5% at LGD 65%, 10.5% at LGD 85% and 10.5% with a 5% margin. This supports the direction and rough size of the effect, not exact threshold values.

## Limitations

- Margin and LGD are illustrative assumptions. The notebook shows how the decision changes when they change.
- Only approved applicants have observed outcomes (selection bias). The backtest says nothing about applicants who were historically rejected, and reject inference is not attempted.
- `CODE_GENDER` is excluded as a conservative modelling choice, but age, family status, number of children, region, occupation and employer type remain and may act as proxies or sensitive attributes. This is an educational exercise, not a demonstration of regulatory compliance, and no fairness audit has been done.
- `prev_refusal_rate` and `prev_credit_app_ratio` encode Home Credit's earlier lending policies, so they partly reflect how applicants were treated before, not only how risky they are.
- `TARGET = 1` means payment difficulties, which is not identical to a full default. The flat margin ignores loan term and pricing.
- Headline numbers come from one main split (absolute AUC varies by about plus or minus 0.005 across splits), one model seed, and bootstrap intervals that cover test-set sampling only. The test set was scored on every rerun during development, so its results were seen repeatedly, and test-set profit at nearby thresholds is displayed in the notebook for information; no hyper-parameter, feature set or threshold was tuned or selected on it.
- The exploratory statistics at the start of the notebook (default rates by group, the `DAYS_EMPLOYED` anomaly, missing-value shares) are computed on the full dataset before splitting. They are descriptive only and no model or threshold is fitted or selected from them.
- The split is random and stratified, not out-of-time. A chronological split would better mimic scoring future applicants, but the data has no absolute application date: its time fields (`DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_CREDIT` and others) are days relative to each application, and only the weekday and hour of application are given. Performance on future applicants, if the population or lending policy shifts, may therefore be lower than reported.
- Only three of the competition's tables are used (not `installments_payments`, `credit_card_balance` or `POS_CASH_balance`).

## Reproducing

1. Obtain the three CSV files from Kaggle as described in [Data source and access](#data-source-and-access) and place them next to the notebook. They are not in the repository.
2. Python 3.9.6 is the tested version: it is recorded in the notebook metadata and was used for the re-run described below. Other Python versions have not been tested. Run `pip install -r requirements.txt`; the file lists minimum versions only, and the package versions behind the originally stored outputs were not recorded.
3. Run `credit_risk_scoring.ipynb` top to bottom (about 4 minutes on a recent laptop). On macOS, LightGBM also needs the OpenMP runtime: `brew install libomp`.

**Reproducibility check.** A re-run of the notebook on Python 3.9.6 (duckdb 1.4.5, lightgbm 4.6.0, pandas 2.3.3, numpy 2.0.2, scikit-learn 1.6.1, matplotlib 3.9.4) completed without errors in about 4 minutes. All LightGBM results, the selected threshold and the simulated gains were identical to the stored outputs. The logistic regression figures differed only in the fourth decimal place (for example, full-feature ROC-AUC 0.7555 versus 0.7556), so expect negligible last-digit variation in those numbers between runs and library builds. The stored outputs in the notebook are from the original run.

## Résumé exécutif (FR)

Ce projet construit un modèle de scoring de risque de crédit sur 307 511 demandes de prêt (taux de défaut de 8,07 %), en combinant trois tables relationnelles via DuckDB.
Un modèle LightGBM atteint un ROC-AUC de 0,769 sur un jeu de test indépendant ; les variables ajoutées gagnent environ 0,8 à 1,0 point d'AUC, essentiellement grâce aux agrégats issus du bureau de crédit et des demandes précédentes, de façon stable sur cinq découpages différents.
Dans une simulation fondée sur des hypothèses illustratives (marge de 10 %, LGD de 45 %), un seuil d'octroi de crédit de 16,5 %, sélectionné sur le jeu de validation, ramène le taux de défaut des prêts accordés de 8,07 % à 5,51 % et génère environ 7,7 % de profit simulé supplémentaire par rapport à l'octroi systématique ; les seuils voisins donnent des résultats très proches.
Les principales limites sont le biais de sélection (seuls les prêts accordés sont observés), un découpage principal unique et une seule graine, et le risque que d'autres variables servent de substituts à des attributs protégés (la variable sexe est exclue, sans audit d'équité).
