# Project Structure

This repository keeps its existing implementation and adds this research documentation. Key expected locations (verify exact filenames against the checkout):

- `src/model.py` — core model/pipeline logic.
- `src/baseline_eval.py` — baseline evaluation entry point.
- `src/amelioration.py` — improvement experiments.
- `backend/` — API, LLM integration, execution/sandbox and tool adapters.
- `configs/default.yaml` — experiment and model configuration.
- `notebooks/demo.ipynb` — interactive demonstration.
- `results/` — machine-readable metrics and benchmark evidence, where present.
- `datasets/` — datasets or dataset instructions, subject to their licenses.
- `docs/` — paper reproduction protocol and project documentation.
