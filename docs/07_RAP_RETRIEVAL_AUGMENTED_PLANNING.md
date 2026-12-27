# Retrieval-Augmented Planning (RAP)

## Purpose
RAP is a central paper contribution: combine retrieved knowledge with the LLM's prior knowledge to generate a diverse set of candidate end-to-end plans, rather than producing a single plan.

## Required behavior
1. Parse the user task and constraints into a normalized task specification.
2. Retrieve relevant external knowledge/resources and record source, timestamp, and relevance.
3. Generate multiple candidate plans (the paper's experimental setup uses P=3).
4. Represent each plan as ordered/dependent actions and subtasks.
5. Compare plans against task requirements and constraints; select/execute according to a documented policy.
6. Retain alternatives and selection rationale for analysis.

## Evaluation
Ablate retrieval, number of plans, and plan-selection strategy. Compare against a single-plan/no-retrieval baseline using identical tasks, seeds, model settings, and compute budgets. Report retrieval quality and end-to-end SR/NPS/CS; do not attribute gains to RAP if other settings changed simultaneously.
