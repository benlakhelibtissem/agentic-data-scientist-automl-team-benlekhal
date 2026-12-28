# AutoML-Agent Research Reproduction
team: benlakhal ibtissem

This repository is being developed around the ICML 2025 paper **“AutoML-Agent: A Multi-Agent LLM Framework for Full-Pipeline AutoML”** by Trirat, Jeong, and Hwang.

> **Reproduction status:** Treat this as an ongoing reproduction. The existence of a module or UI does not prove that the corresponding paper mechanism has been faithfully reproduced. See [`docs/13_PAPER_TO_CODE_MAP.md`](docs/13_PAPER_TO_CODE_MAP.md) and [`docs/REPRODUCTION_REPORT.md`](docs/REPRODUCTION_REPORT.md).

## Research documentation
Start with [`docs/00_PROJECT_SCOPE.md`](docs/00_PROJECT_SCOPE.md), then read the paper overview, architecture, benchmark protocol, and implementation roadmap. The proposed amelioration is explicitly separated from the paper baseline.

**Paper:** https://proceedings.mlr.press/v267/trirat25a.html  
**Full text:** https://arxiv.org/abs/2410.02958  


---

# AutoML-Agent Research Workbench

A multi-agent AutoML pipeline built with LangGraph, using a Qwen model through the Groq API.

* LangGraph multi-agent AutoML: supervisor/planner → cleaning → EDA → features →
  model selection → Optuna tuning → evaluation → reviewer → final test → narrative/report.
* Web interface with pages for runs, results, data questions, history, reports and predictions.
* Ask-Your-Data: a validated tool-based answer path (Python computes every number;
  Qwen only picks the tool/columns and its choice is validated).
* Benchmark that reproduces the reported tables (`results/metrics.csv`).

## Hardware used

| Item | Value |
|---|---|
| OS | Windows 11 (x64) |
| Python | 3.14.0 (`.venv` in this repo) |
| CPU-only | No GPU used — all ML runs on CPU |
| LLM | **None locally** — `qwen/qwen3.8-27b` via the Groq cloud API |

---

## Project structure

```
agentic-data-scientist-automl(aster-research-workbench)/
├── README.md                     # this file
├── requirements.txt              # pinned versions (Python 3.14)
├── configs/default.yaml          # hyper-parameters, seeds (data seed=42), model IDs
├── run_server.py                 # entry point: starts Flask + opens Firefox
├── .env.example                  # optional GROQ_API_KEY template
├── src/
│   ├── model.py                  # paper implementation: agents + modelling core (Eq. refs)
│   ├── amelioration.py           # proposed improvement: planner/evaluator/reviewer upgrades
│   └── baseline_eval.py          # reproduces the original benchmark tables
├── backend/
│   ├── config.py                 # YAML + env configuration
│   ├── llm.py                    # Groq Qwen wrapper (no model download)
│   ├── sandbox.py                # AST allow-list + sandboxed code execution
│   ├── tools.py                  # Ask-Your-Data tools + keyword baseline
│   └── app.py                    # Flask API (/api/*) + /static asset serving
├── frontend/                     # web interface
│   ├── index.html                # application shell + sidebar navigation
│   ├── styles.css                # styles
│   ├── api.js                    # API client (existing /api/* contracts)
│   ├── ui.js                     # reusable components (badges, charts, tables, toasts)
│   ├── views.js                  # page renderers (8 views)
│   └── app.js                    # router, state, live polling, event wiring
├── notebooks/
│   └── demo.ipynb                # interactive inference demo + failure-case inspection
├── scripts/
│   └── make_sample_data.py       # regenerates data/customer_churn.csv (seed 42)
├── data/customer_churn.csv       # bundled synthetic churn data
├── results/                      # exported benchmark tables + metrics.csv
└── runs/                         # created at runtime (SQLite history + artifacts)
```

---
## Quick Start — Windows (Recommended)

The easiest way to launch the project is using the provided `.bat` files. No need to manually enter installation commands.

**1. Start the application**

Double-click `start.bat`.

It automatically:
- Creates the Python virtual environment (`.venv`) if needed.
- Installs the required dependencies.
- Starts the Flask server.
- Makes the web interface available at `http://127.0.0.1:5001`.

**2. Open the interface**

Open your browser and visit:

`http://127.0.0.1:5001`

**3. Configure the AI (Optional)**

Click the ⚙ API button in the bottom-left corner, enter your Groq API key, and select the Qwen model.

Without an API key, the project can still run in deterministic offline-rule mode.

### Other Windows batch files

Double-click them, or run them from the project root. The server uses port 5001.

| File | What it does |
|---|---|
| `start.bat` | Creates `.venv` and installs packages if needed, then starts the server without Docker |
| `start_docker.bat` | Builds the `ds-sandbox` image and starts the server with Docker (Docker Desktop must be running) |
| `restart.bat` | Stops whatever listens on port 5001 and starts the server again |
| `stop.bat` | Stops the server |
| `run_csv_suite.bat` | Runs the ten datasets in `data\csv test`. Start the server first, then answer Y (Docker) or N |

**Note:** Docker Desktop must be running before using `start_docker.bat`.
---
## Setup (exact commands, from the project root)

```powershell
cd project-reproduction-teamX

# 1. create the virtual environment and install pinned dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. (optional) generate the sample data with seed=42
.\.venv\Scripts\python.exe scripts\make_sample_data.py
```

### Give the server your Groq key (Qwen model)

* **In the interface (recommended):** start the server, then click the **⚙ API** button
  (bottom-left), paste your key from https://console.groq.com/keys and pick the Qwen model
  (default `qwen/qwen3.8-27b`). The key lives only in server memory — never in code.
* **Or via environment variable:** create `.env` from `.env.example` / set `GROQ_API_KEY`.
  (Order of precedence: UI key > `GROQ_API_KEY`.)

> Without a key the agents run in deterministic **offline-rule mode** (same as the notebook
> without a GPU), so the workspace and benchmark still work.

---

## Run the workspace (and open it in Firefox)

```powershell
.\.venv\Scripts\python.exe run_server.py
```

The banner prints `URL : http://127.0.0.1:5000` and opens Firefox automatically. If Firefox
does not open, just visit that URL.

What to try:

1. **New run** — upload a CSV (e.g. `data/customer_churn.csv`) and a goal like
   `predict churn`; watch the LangGraph stages stream live.
2. **Dataset / EDA / Models / Evaluation** — profile, quality findings, plots, leaderboard,
   confusion matrix / ROC / residuals.
3. **Predictions** — single record or CSV upload.
4. **Reports** — `report.pdf` / `business_report.pdf` download.
5. **AI Data Scientist** — chat; Python calculates every number, Qwen picks the tool.

Stop the server with `Ctrl+C` in that terminal window.

---

## Reproduce the benchmark tables

```powershell
.\.venv\Scripts\python.exe -m src.baseline_eval
```

This runs the offline unit tests, trains the pipeline on `runs/benchmark`, scores the
15-question development set with **baseline_v6** (keyword) vs **tool_based**, and writes:

* `results/metrics.csv` — method-level summary (the report table)
* `results/benchmark_dev_results.csv` — per-question rows
* `results/benchmark_dev_summary.json` — same summary as JSON

Current numbers (offline rules; see `results/metrics.csv`):

| method | tool_correct | answer_correct | tool_correct 95% CI | answer_correct 95% CI |
|---|---|---|---|---|
| baseline_v6 | 0.40 | 0.467 | 0.20–0.64 | 0.25–0.70 |
| tool_based | 1.00 | 1.00 | 0.80–1.00 | 0.80–1.00 |

---

## Before/after and ablation tables

The same command also runs each variant (base, ameliorated, no tuning, no threshold search,
no leakage filter) in a fresh process and writes `results/before_after.csv` and
`results/ablation.csv`: test scores, reviewer verdict, seconds, peak memory and LLM call counts.
The datasets are listed under `evaluation` in `configs/default.yaml`; three small synthetic
failure cases (`stress_*`) are generated with seed 42. The project uses no GPU, so there is no VRAM figure.

---

## Run the ten-dataset interface experiment

The supplied ten-dataset CSV suite can be run through the **actual web interface API** with:

```powershell
# Start the server in one terminal:
$env:PORT = "5001"   # the runner expects port 5001
.\\.venv\\Scripts\\python.exe run_server.py

# In another terminal, from the project root:
.\\.venv\\Scripts\\python.exe scripts\\run_csv_suite.py --datasets-dir "data\\csv test" --list-only
.\\.venv\\Scripts\\python.exe scripts\\run_csv_suite.py --datasets-dir "data\\csv test"
```

The runner executes one dataset at a time, waits for the LangGraph run, resolves a `needs_input` target prompt using the dataset's known target, saves the complete run JSON/logs/reports, and submits the paired 25-row feature-only prediction CSV to the completed model. Outputs are saved in a timestamped folder under `results/csv_suite/`. The paired prediction CSVs have no labels, so their predictions cannot be used to calculate external test metrics.

See [`docs/14_TEN_DATASET_SUITE.md`](docs/14_TEN_DATASET_SUITE.md) for the dataset-to-target map, command options, output layout, and reporting cautions.

---

## Run the interactive demo notebook

```powershell
.\.venv\Scripts\pip.exe install nbconvert ipykernel
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute notebooks\demo.ipynb --output demo_executed.ipynb
```

or open `notebooks/demo.ipynb` in Jupyter and run all cells. It walks through the pipeline,
Ask-Your-Data, new-row prediction, and the **qualitative failure cases** (questions the
system must refuse).

---

## Notes and limitations

* The reviewer/evaluator decisions use development data only; the 20% test set is scored
  once per run by `final_test`.
* The sandbox falls back to a restricted subprocess when Docker is unavailable
  (the notebook's Colab behaviour) — fine for trusted data.
* Groq keys submitted through the UI are kept in memory and dropped on restart.
* `qwen/qwen3.8-27b` is the default; switch models in the UI or in
  `configs/default.yaml`.

## Planning, scores and ablations
- The planning agent compares 3 candidate plans out of 5 (standard, class weights, missing-value marks, engineered features, class weights + engineered). Retrieval uses local notes (`configs/knowledge.json`) and past cases, not web search.
- Every run writes SR / NPS / CS to `paper_scores.json`. SR uses a project rubric, not the paper's.
- `python scripts/run_ablation.py data/suite/loan_default.csv:default --seeds 5 --out results/ablation/study` compares one plan, 3 plans without retrieval and 3 plans with retrieval. Then run `python scripts/summarise_ablation.py results/ablation/study`.
- `start_docker.bat` runs generated code in a Docker container. In this mode the server refuses to run it locally if Docker is unavailable.
- The study in `results/ablation/study` ran in rule-based mode (no LLM), outside Docker. Tables `results/before_after.csv` and `results/ablation.csv` were regenerated with this code (offline rules). NPS is test F1 for classification. The report source is `docs/AutoML_Report.tex`.

### Reproduce the ten-dataset study (report Tables 5 and 8)

Run without a Groq key (rule mode), from the project root in PowerShell. Use a new `--out` folder, because finished runs in an existing folder are skipped.

```powershell
.\.venv\Scripts\python.exe scripts\run_ablation.py `
  data\suite\credit_card_fraud.csv:is_fraud `
  data\suite\diabetes_risk.csv:diabetes `
  data\suite\employee_attrition.csv:left_company `
  data\suite\heart_disease.csv:heart_disease `
  data\suite\hotel_cancellation.csv:canceled `
  data\suite\insurance_claim.csv:claim_filed `
  data\suite\loan_default.csv:default `
  data\suite\machine_failure.csv:failure `
  data\suite\marketing_response.csv:responded `
  data\suite\student_dropout.csv:dropout `
  --seeds 5 --out results\ablation\study_new
.\.venv\Scripts\python.exe scripts\summarise_ablation.py results\ablation\study_new
```
