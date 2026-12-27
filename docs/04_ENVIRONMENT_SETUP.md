# Environment Setup

## Requirements
Use a supported Python version compatible with the pinned packages in `requirements.txt`. Create an isolated virtual environment. Install dependencies from the repository root:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Secrets and model provider
Copy `.env.example` to `.env`, then add a valid API key and a model identifier currently supported by the selected provider. Never commit `.env` or paste keys into notebooks/reports. Model names change; verify availability with the provider before running a benchmark.

## Reproducibility record
For every run record Python/package versions, OS, CPU/GPU, provider/model ID, temperature, token limits, prompt/config version, random seed, dataset version/hash, and timestamp.

## Smoke test
Run the repository's documented server/test command and a tiny local dataset before starting a full experiment. Save logs and the exact command used. The precise launch command may differ by checkout; see the root README and scripts.
