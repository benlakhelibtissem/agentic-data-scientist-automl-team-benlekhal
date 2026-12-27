# Datasets and Tasks

The paper reports seven downstream tasks and fourteen datasets, spanning multiple data modalities and task types. Use the paper's dataset table and supplementary material as the authoritative benchmark manifest.

For every dataset, record: task, modality, source URL, license, version/hash, features, target, official train/validation/test split, preprocessing restrictions, metric, and any constraints in the user request.

## Data handling rules
- Do not silently substitute a convenient CSV for a paper benchmark.
- Preserve official splits; prevent train/test leakage.
- Record missing-value handling, feature filtering, encoding, scaling, augmentation, and data retrieval steps.
- Respect licenses and terms of use; do not redistribute restricted datasets.
- If a dataset is unavailable, mark the benchmark as not reproduced and explain the substitute separately.

A local tabular demo is useful for checking the software but is not equivalent to reproducing the paper's multi-task/multi-dataset evaluation.
