# Project Structure

This repository keeps its existing implementation and adds this research documentation. Key expected locations (verify exact filenames against the checkout):

- `src/model.py` — core model/pipeline logic.
- `src/baseline_eval.py` — baseline evaluation entry point.
- `src/amelioration.py` — improvement experiments.
- `backend/` — API, LLM integration, execution/sandbox and tool adapters.
- `configs/default.yaml` — experiment and model configuration.
- `demo.ipynb` / `demo_executed.ipynb` — interactive demonstration and recorded run.
- `results/` — machine-readable metrics and benchmark evidence, where present.
- `datasets/` — datasets or dataset instructions, subject to their licenses.
- `docs/` — paper reproduction protocol and project documentation.

Do not move or rename modules solely to imitate another repository. If the instructor requires a particular layout, provide thin entry-point wrappers while preserving internal modularity.

Before submission remove caches, secrets, local databases, temporary model outputs, and large generated artifacts that are not required. Keep `.env` private; commit only `.env.example`.
