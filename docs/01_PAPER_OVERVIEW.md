# Paper Overview

## Problem
Many LLM-based AutoML systems automate only part of the machine-learning workflow. AutoML-Agent targets the full pipeline, from interpreting a task and finding relevant data/resources through model construction and deployment.

## Main ideas reported by the paper
1. A manager-led multi-agent workflow.
2. Retrieval-Augmented Planning (RAP): retrieve external/relevant knowledge and generate multiple alternative end-to-end plans rather than committing to one plan.
3. Plan decomposition into subtasks (for example, data preprocessing and neural-network design), assigned to specialized prompted agents and executed in parallel where possible.
4. Multi-stage verification that checks the request and execution results and feeds failures back to code generation.

## Experimental headline
The paper evaluates seven downstream tasks on fourteen datasets and reports results under constraint-free and constraint-aware settings. It averages five independent runs. The reported metrics include Success Rate (SR), Normalized Performance Score (NPS), and Comprehensive Score (CS).

## Important interpretation
This is not simply “ask an LLM to write sklearn code.” The research contribution is the combination of diverse retrieval-informed plans, specialized subtask solving, and verification across a full AutoML workflow.

## Read alongside
- Main paper: https://arxiv.org/abs/2410.02958
- PMLR proceedings: https://proceedings.mlr.press/v267/trirat25a.html
