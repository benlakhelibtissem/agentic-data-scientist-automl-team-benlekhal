# Implementation Roadmap

## Phase 0 — Reproducible baseline
Confirm the repository installs, run existing tests, trace current workflow, pin dependencies, and save a baseline run with complete logs.

## Phase 1 — Paper-faithful workflow
Implement request verification, normalized task specification, RAP retrieval, multiple candidate plans, decomposition, specialized agents, parallel execution, and explicit multi-stage verification. Add unit/integration tests per stage.

## Phase 2 — Benchmark reproduction
Create a paper-aligned dataset/task manifest. Implement SR grading, NPS, and CS exactly. Run the available paper tasks under matched settings and repeat independent runs. Clearly mark unavailable tasks.

## Phase 3 — Amelioration
Add quality-aware retrieval/selection behind a configuration flag. Run controlled ablations against the faithful baseline.

## Phase 4 — Submission quality
Clean repository, remove secrets/caches, create a one-command demo, include pinned requirements and config, produce results CSV/plots, and write a 6–8 page report with limitations and a paper-to-code map.

## Definition of done
A reader can install the project, reproduce a documented experiment, trace every reported number to raw results, and distinguish paper reproduction from the proposed extension.
