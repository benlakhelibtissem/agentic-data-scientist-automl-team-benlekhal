# Reproduction Report — Working Template

## Paper
Trirat et al., “AutoML-Agent: A Multi-Agent LLM Framework for Full-Pipeline AutoML,” ICML 2025, PMLR 267, 60099–60146.

## Summary
State which parts of the method were implemented and which paper experiments were reproduced. Do not use “full reproduction” unless all required tasks/settings are matched and supported by evidence.

## Method
Describe request verification, RAP, candidate plans, decomposition, specialist agents, parallel execution, and multi-stage verification. Cite the exact paper sections/appendix prompts used.

## Experimental setup
List tasks/datasets, splits, metrics, LLM/provider, prompts, plan count, candidate count, seeds, hardware, software versions, and deviations.

## Results
Insert tables generated from raw result files. Report mean ± standard deviation across independent runs. Include SR rubric breakdown, task metric, NPS, and CS.

## Ablation and amelioration
Compare faithful baseline with each ablation and the proposed quality-aware variant under matched conditions. Explain negative or inconclusive results.

## Failure analysis
Discuss invalid requests, retrieval mismatch, plan errors, code-generation failures, execution failures, constraint violations, and deployment failures with representative examples.

## Limitations
List unavailable datasets, reduced run counts, model/provider substitutions, compute differences, incomplete modalities, and any unimplemented paper component.

## Reproducibility
Provide commands, config paths, environment lock/pins, dataset access instructions, and artifact locations.
