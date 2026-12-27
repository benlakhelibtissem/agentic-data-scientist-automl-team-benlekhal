# Paper-to-Code Map

Use this table as a living audit. “Present in repository” means a likely implementation location exists; it does not establish faithful behavior. Confirm each row by tracing functions and running tests.

| Paper component | TeamX location to inspect | Evidence required |
|---|---|---|
| Manager / request intake | `backend/` and workflow code | Request schema, manager trace |
| Request verification | `backend/` | Valid/invalid request tests and feedback |
| Prompt/task analysis | `src/model.py`, `backend/` | Structured task specification |
| RAP retrieval | retrieval module to implement/verify | Retrieved sources, query, ranking, provenance |
| Multiple candidate plans | planning module to implement/verify | At least configured P candidate plans saved |
| Plan decomposition | orchestration/workflow code | Subtask graph and dependencies |
| Specialized agents | LLM/agent modules | Distinct role contracts and outputs |
| Parallel execution | workflow/executor | Concurrency trace and dependency correctness |
| Multi-stage verification | reviewer/evaluation code | Separate verification decisions and repair trace |
| Baseline evaluation | `src/baseline_eval.py` | Reproducible per-task results |
| Amelioration | `src/amelioration.py` | Matched baseline/variant experiment |
| Demo | notebook(s) | Clean run from setup to output |

## Current audit status
This file is a mapping template, not a completed code audit. Mark each component `implemented`, `partial`, `missing`, or `not verified` only after code inspection. Link the relevant function and test in the evidence column during implementation.
