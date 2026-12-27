# Experiment Logbook

Create one record per run. Suggested fields:

`run_id, timestamp, git_commit, condition, dataset, task, seed, provider, model, prompt_version, config_path, retrieval_enabled, plan_count, candidate_count, parallelism, verification_enabled, SR, task_metric, NPS, CS, runtime_seconds, token_cost, exit_status, failure_reason, artifact_path`

Keep raw results immutable. Store aggregate summaries separately and generate them with scripts. When correcting a bug, rerun affected conditions and mark superseded runs; do not overwrite failed runs.

## Run checklist
- [ ] Dataset and split verified
- [ ] Config and model ID recorded
- [ ] Seed and environment recorded
- [ ] Raw logs and generated code saved
- [ ] Verification evidence saved
- [ ] Metrics calculated by script
- [ ] Failure cases categorized
