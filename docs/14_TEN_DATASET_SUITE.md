# Ten-dataset interface experiment

This experiment runner submits the ten supplied training CSVs through the **running TeamX Flask interface**. It does not call `src.model.pipeline_run()` directly, so the runs exercise the same HTTP upload, LangGraph workflow, escalation/resume, artifact, and prediction endpoints used by the browser.

## Dataset matrix

| Dataset | Training file | Target | Task expected |
|---|---|---|---|
| Credit-card fraud | `credit_card_fraud_train.csv` | `is_fraud` | Binary classification |
| Diabetes risk | `diabetes_risk_train.csv` | `diabetes` | Binary classification |
| Employee attrition | `employee_attrition_train.csv` | `left_company` | Binary classification |
| Heart disease | `heart_disease_train.csv` | `heart_disease` | Binary classification |
| Hotel cancellation | `hotel_cancellation_train.csv` | `canceled` | Binary classification |
| Insurance claim | `insurance_claim_train.csv` | `claim_filed` | Binary classification |
| Loan default | `loan_default_train.csv` | `default` | Binary classification |
| Machine failure | `machine_failure_train.csv` | `failure` | Binary classification |
| Marketing response | `marketing_response_train.csv` | `responded` | Binary classification |
| Student dropout | `student_dropout_train.csv` | `dropout` | Binary classification |

Each dataset folder also contains a `*_prediction_test.csv` with 25 feature-only rows. The runner submits these to the fitted run's `/predict` endpoint and saves predictions. Since these files contain no ground-truth target, they are **not** used to calculate external test accuracy, F1, or AUC.

## Run it

1. Extract `csv test.rar` so the folder structure is:

   ```text
   csv test/
   ├── credit_card_fraud/
   │   ├── credit_card_fraud_train.csv
   │   └── credit_card_fraud_prediction_test.csv
   ├── diabetes_risk/
   └── ... (eight more dataset folders)
   ```

2. Install the project's pinned dependencies and start the server:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe run_server.py
   ```

3. In a second terminal, from the TeamX project root, list the detected pairs:

   ```powershell
   .\.venv\Scripts\python.exe scripts\run_csv_suite.py --datasets-dir "..\csv test" --list-only
   ```

4. Run all ten through the interface:

   ```powershell
   .\.venv\Scripts\python.exe scripts\run_csv_suite.py --datasets-dir "..\csv test"
   ```

Optional flags:

- `--timeout-minutes 120` increases the per-dataset timeout.
- `--poll-seconds 5` changes status polling interval.
- `--skip-predictions` skips the feature-only prediction CSVs.
- `--start-from heart_disease` resumes the suite from one dataset key. This creates a new output folder; it does not reuse old runs.
- `--base-url http://127.0.0.1:5000` changes the interface URL.

The runner executes datasets **sequentially** because the backend uses a shared lock around pipeline execution. It initially asks the supervisor to infer the target from the natural-language goal. If the real workflow pauses with `needs_input`, the runner resumes that run with the known target column and records `needs_input_resolved=true`. This both allows the full suite to continue and measures how often the supervisor needed human escalation.

## Saved evidence

A timestamped directory is created under `results/csv_suite/`:

```text
run_YYYYMMDD_HHMMSS/
├── summary.csv
├── summary.json
├── server_settings.json
├── runs/
│   └── <dataset>/
│       ├── created.json
│       ├── run_result.json
│       ├── workflow_log.txt
│       ├── workflow_steps.json
│       ├── decisions.json
│       ├── profile.json
│       ├── warnings.json
│       ├── checks.json
│       └── plan.json
├── predictions/
│   ├── <dataset>_predictions.csv
│   └── <dataset>_prediction_response.json
└── reports/
    └── <dataset>_<artifact>
```

The summary contains each run ID, status, detected target, detected task, selected model, metric values, validation scores, review verdict, warnings, elapsed time, escalation flag, and prediction-row count.

## Reporting cautions

- A completed run means the application completed its configured workflow; it does not by itself prove faithful reproduction of the ICML paper.
- Report the exact dataset split, random seed, CV folds, tuning trials, LLM provider/model, and whether the LLM was configured. The script snapshots the server settings, while the project configuration supplies the local pipeline settings.
- Do not compare these internal validation/test metrics with the separate prediction CSVs as if they had labels.
- Keep failed runs and warnings. They are evidence for the critical analysis; do not silently discard them.
- For scientific reporting, rerun important experiments with multiple seeds and report variability. The supplied configuration currently fixes seeds and uses one run per dataset.
