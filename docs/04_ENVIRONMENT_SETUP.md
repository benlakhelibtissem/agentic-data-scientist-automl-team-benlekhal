# Environment Setup

## Requirements
Use a supported Python version compatible with the pinned packages in `requirements.txt` (tested with Python 3.14 on Windows 11). Create an isolated virtual environment. Install dependencies from the repository root:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Secrets and model provider
Enter your Groq API key in the web interface, or set the `GROQ_API_KEY` environment variable before starting the server. A key entered in the interface is saved locally in `configs/.secrets.json`, which is excluded from Git. Never commit this file or paste keys into notebooks or reports.

The default model is set in `configs/default.yaml` and can be changed in the interface. Model names change, so verify availability with Groq before running a benchmark.

## Reproducibility record
For every run record Python/package versions, OS, CPU/GPU, provider/model ID, temperature, token limits, prompt/config version, random seed, dataset version/hash, and timestamp.

## Smoke test
Start the server with `python run_server.py`, then run a small local dataset such as `data/customer_churn.csv` with the goal `predict churn` before starting a full experiment. Save the logs and the exact command used.
