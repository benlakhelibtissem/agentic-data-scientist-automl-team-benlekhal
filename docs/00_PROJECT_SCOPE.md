# TeamX — AutoML-Agent Reproduction

## Research target
Trirat, Patara, Wonyong Jeong, and Sung Ju Hwang. “AutoML-Agent: A Multi-Agent LLM Framework for Full-Pipeline AutoML.” *Proceedings of the 42nd International Conference on Machine Learning*, PMLR 267, 2025, pp. 60099–60146. https://proceedings.mlr.press/v267/trirat25a.html

## Goal
Reproduce the central mechanisms of AutoML-Agent in a runnable, inspectable project: request validation, retrieval-augmented planning (RAP), decomposition into specialized subtasks, parallel agent execution, multi-stage verification, and delivery of an executable/deployable ML solution.

## What counts as reproduction
A feature is reproduced only when its behavior is implemented, exercised by a test or experiment, and supported by saved evidence. A similarly named class, prompt, or UI screen is not evidence by itself.

## Scope boundaries
- Treat the paper and its appendices as the specification.
- Record any changes in LLM provider/model, prompts, retrieval sources, datasets, compute, or execution environment.
- Report partial reproduction honestly. Do not claim all paper experiments if only a subset is run.
- Keep the proposed improvement separate from the faithful baseline so its effect can be measured.

## Deliverables
Runnable source, pinned environment, reproducible configs, benchmark scripts, raw run records, aggregate metrics, ablations, demo notebook, and a research report describing deviations and limitations.
