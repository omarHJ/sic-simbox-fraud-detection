# Voyager SIM-box Detection

Team Voyager, Samsung Innovation Campus AI capstone.

A SIM box is an illegal device full of SIM cards. It turns international calls into local calls, so operators lose the international call fee.
This project reads mobile call records, scores every SIM card, and shows fraud analysts a short, ranked list of suspicious SIMs.

- **Data:** the labelled, simulated [FraudZen dataset](https://zenodo.org/records/15706356) (CC BY 4.0). It has 54 simulation runs in 5 fraud-strategy families.
- **Main model:** tuned XGBoost, one model for each observation window (1 h, 6 h and 24 h after a SIM's first activity). See [the final model decision](reports/final_model_decision.md).
- **Compared with:** threshold rules, logistic regression, CatBoost, and Kumo-Tabular (NVIDIA's tabular foundation model).
- **System:** a FastAPI service scores SIMs and stores alerts in PostgreSQL. A Streamlit dashboard shows:
  - ranked alerts;
  - SHAP reasons for each alert;
  - the SIM's call network;
  - confirm and dismiss buttons;
  - a PDF report.

## Results

These results come from the held-out **test runs**, used once. The thresholds were chosen on validation before the test.
"New SIMs" are phone numbers that never appear in the training data.
"Correct alerts" counts real SIM-box cards in the top 10 alerts of each test run (8 runs, 80 alerts). One test run has only 5 cards, so 75/80 is the best possible score.

| Window | PR-AUC, all SIMs | PR-AUC, new SIMs | Correct alerts | Cards caught (new SIMs) |
| --- | ---: | ---: | ---: | ---: |
| 1 h | 0.901 | 0.923 | 68/80 | 84% |
| 6 h | 0.976 | 0.980 | 75/80 | 97% |
| 24 h | 0.973 | 0.980 | 68/80 | 96% |

The source files are `reports/final_results/boosting_test_summary.csv` and `kumo_test_summary.csv`.

More reports:
- [validation comparison](reports/boosting_validation.md)
- [thresholds](reports/threshold_analysis.md)
- [robustness](reports/robustness_updated.md)
- [leakage audit](reports/leakage_audit.md)
- [LLM case summaries](reports/llm_integration.md)
- [figures](reports/figures/)

## Project layout

| Folder | What is inside |
| --- | --- |
| `src/data/` | Reading FraudZen runs (`extract.py`), the run split and the phone-number split (`split.py`) |
| `src/features/` | Traffic, mobility and data features (`traffic_mobility.py`), call-graph features (`sim_graph_features.py`, `graph_features.py`), the call network for the dashboard (`call_network.py`), building the feature files (`build_dataset.py`) |
| `src/models/` | Shared pipeline, baselines, XGBoost/CatBoost (`tree_models.py`, `boosting_validation.py`), Kumo-Tabular (`kumo_tabular.py`) |
| `src/evaluation/` | Metrics, early detection, thresholds, robustness, leakage audit, SHAP (`explainability.py`), case summaries (`case_summary.py`, `llm_client.py`) |
| `src/utils/replay.py`, `src/utils/live_replay.py` | Replay call records in time order; send SIMs to the API as soon as each window has passed |
| `api/` | FastAPI service: scoring, SHAP reasons, alert storage |
| `dashboard/` | Streamlit dashboard for analysts |
| `notebooks/` | Exploration notebooks and the final-fit and final-test scripts |
| `reports/` | Results, the decision note and figures |
| `tests/` | Automated tests |

## Setup

Use Python 3.11 or 3.12.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

Kumo-Tabular and CatBoost need extra packages. Kumo-Tabular also works best on a GPU, for example in Colab:

```powershell
python -m pip install -r requirements-colab.txt
```

## 1. Build the feature files

Download FraudZen and unzip it. Then point the build at the `FraudZen_Cdrs` folder:

```powershell
python -m src.features.build_dataset --fraudzen-root "D:\path\to\FraudZen_Cdrs"
```

It writes three files to `data/processed/`: `train_features.parquet`, `validation_features.parquet` and `test_features.parquet`.
Each row is one SIM in one run and one window (1, 6 or 24 h), with its 16 features and its label.

How the data is split:
- **Whole runs** go to train, validation or test (38/8/8 runs). Each fraud family gets its own share.
- Normal phone numbers also repeat across runs. Each number is kept in **one** split only, and the column `seen_in_train` marks the rest.
- See `configs/config.yaml` for the seed and split settings.

## 2. Train and evaluate

```powershell
python -m src.models.boosting_validation --processed-dir data/processed
python notebooks/boosting_final_test.py
```

- Both commands also train CatBoost, so install `requirements-colab.txt` first.
- The first command compares XGBoost and CatBoost on validation. It only reads the train and validation files.
- The second command fits the final models, chooses the thresholds on validation, and scores the test set once. It saves `models/checkpoints/boosting/xgboost_{1,6,24}h.joblib`.
- Model files are not stored in git. Share them with the team directly.

Other checks:

```powershell
python -m src.evaluation.leakage_audit --help
python -m src.evaluation.robustness --help
python -m src.evaluation.threshold_analysis --help
```

## 3. Run the demo

### With Docker (recommended)

1. Put the three model files in `models/checkpoints/boosting/`.
2. Copy `.env.example` to `.env`, and change the password. Add `OPENROUTER_API_KEY` only if you want LLM-written summaries. Do not commit `.env`.
3. Start everything:

```powershell
docker compose up --build
```

- The API runs at http://localhost:8000. Check http://localhost:8000/health: it should list windows `[1, 6, 24]` and their thresholds.
- The dashboard runs at http://localhost:8501.
- The model files were saved on Linux. XGBoost on Windows cannot read them, so use Docker on Windows.

### Without Docker

Without `DATABASE_URL`, alerts are kept in memory until the API stops.

```powershell
uvicorn api.main:app --port 8000
```

```powershell
streamlit run dashboard/app.py
```

`DEMO_MODEL=1` starts the API with fake scores, to try the dashboard without a model.

### Files to upload in the dashboard

**A feature table.** It holds one validation run's rows, as CSV:

```powershell
python -c "import pandas as pd; v = pd.read_parquet('data/processed/validation_features.parquet'); v[v.run_id == 'all_naive/all_naive_3%_50sims'].to_csv('demo_features.csv', index=False)"
```

**Call records** of the same run, for the call-network view:

```powershell
python -c "from src.data.extract import extract_fraudzen_scenario as load; load(r'D:\path\to\FraudZen_Cdrs\all_naive\all_naive_3%_50sims', run_id='all_naive/all_naive_3%_50sims').to_csv('demo_calls.csv', index=False)"
```

In the dashboard:
1. Upload `demo_features.csv` and click **Score SIMs**.
2. Upload `demo_calls.csv`.
3. Pick an alert. You will see why it was flagged (SHAP) and its call network.
4. Generate a case summary, then approve or reject it. Approving a summary does not confirm fraud.
5. Confirm or dismiss the alert, or download its PDF report.

### Replay a run like live traffic

Instead of uploading a feature table, you can replay one run's call records into the API:

```powershell
python -m src.utils.live_replay --run-dir "D:\path\to\FraudZen_Cdrs\all_naive\all_naive_3%_50sims" --pause 2 --show-truth
```

How it works:
- A clock moves through the run, one simulated hour per step.
- At each step, only the calls made up to that moment are used.
- A SIM is scored for a window (1, 6 or 24 h after its first activity) as soon as that window has passed. Its alert appears in the dashboard right away.
- At the end of the run, SIMs whose 24 h window is still open are scored with what was seen.

The rows it builds are identical to the feature files: checked on all 14,619 rows of `all_naive_3%_50sims`.

Useful options:
- `--pause` waits that many real seconds after each step, so the audience can watch alerts arrive.
- `--dry-run` builds the rows without calling the API.
- `--show-truth` prints how many alerts are real SIM-box cards. Labels are never sent to the API.

The dashboard shows at most 10 alerts for each run, day and window. That is the daily alert budget an analyst can review.

### API settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_DIR` | `models/checkpoints/boosting` | Folder with one model file for each window |
| `MODEL_NAME` | `xgboost` | File names are `<MODEL_NAME>_<hours>h.joblib` |
| `MODEL_PATH` | not set | One model file for every window (overrides `MODEL_DIR`) |
| `ALERT_THRESHOLD` | `0.5` | Only used when a model file has no saved threshold |
| `DAILY_ALERT_BUDGET` | `10` | Alerts shown per run, day and window |
| `DATABASE_URL` | not set | PostgreSQL address. Without it, alerts are kept in memory |
| `API_URL` | `http://localhost:8000` | Where the dashboard finds the API |
| `CALLS_PATH` | not set | Default call-records CSV for the network view |
| `OPENROUTER_API_KEY` | not set | Lets the LLM help write case summaries through OpenRouter. Without it, use the template summary (no external call) |
| `OPENROUTER_MODEL` | see `src/evaluation/llm_client.py` | Which OpenRouter model writes the summaries |

## Run the tests

```powershell
python -m pytest
```

GitHub Actions runs the same tests on every push and pull request.

## Rules we follow

- Original and generated data stay out of git. Only the tiny files in `data/sample/` are committed.
- A whole simulation run belongs to exactly one split, and so does each normal phone number.
- Model choice and thresholds use validation only. The test set is used once, for the final result.
- No feature uses another SIM's fraud label.
- SHAP reasons and case summaries explain the model. They do not prove fraud, and an analyst reviews every alert.

## Online demo

`streamlit_app.py` runs the API and the dashboard as one app for [Streamlit Community Cloud](https://share.streamlit.io).
It uses the model files in `deploy/models` and one simulated FraudZen validation run in `deploy/demo`.

- **Deploy:** a repo admin creates an app from this repo, branch `main`, file `streamlit_app.py`, Python 3.12.
- **Storage:** alerts are kept in memory and shared by all visitors. "Reset the demo" or an app restart brings them back.
- **AI summaries:** add `OPENROUTER_API_KEY = "..."` in the app's Settings > Secrets, never in the repo. Without it, summaries use the template text.
- **Sleep:** the free host pauses the app after 12 hours without visitors. The next visitor wakes it up from the page.

## Team

| Member | Role |
| --- | --- |
| Sameeh Ekmail | Team leader and ML lead: Kumo-Tabular, final fit and test |
| Lina Al-Hussain | Data engineer: FraudZen extraction, cleaning, traffic and mobility features, replay |
| Mustafa Muthana | Baseline modeler: shared pipeline, baselines, XGBoost and CatBoost, GitHub |
| Omar Jaber | Graph and feature specialist: call-graph features, feature selection, call-network view |
| Mohamed Hamzah Shammout | Evaluation and XAI: metrics, early detection, robustness, SHAP, leakage audit, case summaries |
| Mohamad Hijazi | Backend and dashboard: FastAPI, PostgreSQL, Streamlit, Docker |

Source data: FraudZen synthetic call records by Anne Josiane Kouam, Aline Carneiro Viana and Alain Tchana, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
