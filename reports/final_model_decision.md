# Final model decision

**Main model: tuned XGBoost.** It is the model behind the API and the dashboard.
Kumo-Tabular and CatBoost remain in the report as comparison models.

## Why XGBoost

The choice is based on the **validation** set. The test set is only used to report the final result.

Validation, SIMs not seen in training (new SIMs):

| Window | Model | PR-AUC | Correct alerts in the top 10 per run |
| --- | --- | ---: | ---: |
| 1 h | **XGBoost** | 0.945 | **71/80** |
| 1 h | Kumo-Tabular | 0.946 | 61/80 |
| 1 h | CatBoost | 0.951 | 68/80 |
| 6 h | **XGBoost** | 0.990 | 75/80 |
| 6 h | Kumo-Tabular | 0.988 | 75/80 |
| 6 h | CatBoost | 0.988 | 75/80 |
| 24 h | **XGBoost** | 0.993 | 75/80 |
| 24 h | Kumo-Tabular | 0.994 | 75/80 |
| 24 h | CatBoost | 0.994 | 75/80 |

One validation run has only 5 SIM-box cards, so 75/80 is the best possible score.

- **The analyst's workload decides it.** At 1 h, XGBoost puts 71 real SIM-box cards in the top 10 alerts per run. Kumo-Tabular puts 61. PR-AUC is almost the same for all three models.
- **At 6 h and 24 h, the three models are tied.**
- **XGBoost is simpler to run.** It is a small file, fast on a CPU, and needs no GPU or 110 MB model weights.
- **XGBoost is easy to explain.** Exact SHAP values come from the trees themselves, so every alert shows its reasons.

## Final test result (held-out test runs, used once)

Thresholds were frozen on validation before the test. Source: `reports/final_results/boosting_test_summary.csv` and `kumo_test_summary.csv`.

| Window | Population | XGBoost PR-AUC | Kumo-Tabular PR-AUC | CatBoost PR-AUC | XGBoost correct alerts |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 h | all SIMs | 0.901 | 0.870 | 0.900 | 68/80 |
| 1 h | new SIMs | 0.923 | 0.922 | 0.935 | 67/80 |
| 6 h | all SIMs | 0.976 | 0.971 | 0.976 | 75/80 |
| 6 h | new SIMs | 0.980 | 0.983 | 0.984 | 75/80 |
| 24 h | all SIMs | 0.973 | 0.980 | 0.989 | 68/80 |
| 24 h | new SIMs | 0.980 | 0.993 | 0.996 | 68/80 |

These numbers are reported as they are. The models were not changed after the test.

## Change from the submitted plan

The plan named Kumo-Tabular as the main model and XGBoost as the model to beat.
On validation, Kumo-Tabular did not beat XGBoost: it tied at 6 h and 24 h and was weaker at 1 h.
So the team kept XGBoost as the main model and reports Kumo-Tabular as the model from outside the course that was tested.

## Model files used by the API

`models/checkpoints/boosting/xgboost_{1,6,24}h.joblib`, one model per window.
They are not stored in git (see `.gitignore`).

- These files come from a later re-run of `notebooks/boosting_final_test.py` with the same settings (depth 6, 300 rounds, learning rate 0.05, seed 44).
- XGBoost samples rows and columns (0.8 each), so the re-run gives slightly different trees. Its validation thresholds are 0.493 (1 h), 0.333 (6 h) and 0.450 (24 h), instead of the frozen 0.488, 0.382 and 0.414.
- The API uses the threshold saved inside each file, because it was chosen on validation for that exact model.
- On the test runs, these files give PR-AUC within 0.001 of the frozen results.
- **The report uses the frozen results above.**
- The files were saved on Linux. Windows builds of XGBoost cannot read them, so run the API with Docker, which uses Linux.
