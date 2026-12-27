# Proposed Amelioration: Quality-Aware Plan and Retrieval Selection

This is a proposed extension, not a contribution claimed by the original paper. Its purpose is to improve the reliability of retrieved evidence and candidate-plan selection.

## Hypothesis
Ranking retrieved cases by task similarity alone can surface examples that are semantically related but operationally unsuitable. Adding quality/reliability signals may improve plan usefulness and reduce failed executions.

## Candidate design
For each retrieved item, store task type, modality, constraints, dataset scale, method, outcome, verification status, metric, and provenance. Rank using a transparent weighted score combining task similarity, constraint compatibility, evidence quality, and verified execution success. Keep weights configurable and avoid using test-set outcomes to select plans.

## Experiment
Compare (A) no retrieval, (B) similarity-only retrieval, and (C) quality-aware retrieval. Hold model, plan count, prompt, compute budget, datasets, and seeds fixed. Report SR/NPS/CS, retrieval precision on a manually judged sample, runtime, and cost. Include failure analysis and confidence intervals where sample size permits.

## Acceptance criteria
Accept the change only if it improves the pre-registered primary metric without materially degrading task performance, constraint satisfaction, or cost. If results are inconclusive, report them as inconclusive.
