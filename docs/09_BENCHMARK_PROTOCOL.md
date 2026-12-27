# Benchmark Protocol

## Paper metrics
- **Success Rate (SR):** paper-defined graded success of generated code/solution. Preserve the paper's rubric and report the grade distribution, not just a binary pass rate.
- **Normalized Performance Score (NPS):** task performance normalized as specified by the paper. For lower-is-better loss metrics, the paper gives `NPS = 1 / (1 + s)`. If a solution cannot run, NPS is zero.
- **Comprehensive Score (CS):** `CS = 0.5 × SR + 0.5 × NPS`.

Use the task-specific metric from the benchmark manifest (for example, accuracy/F1 or a regression loss); do not compare raw scores across different tasks as if they were the same metric.

## Experimental controls
The paper reports five independent runs and RAP settings P=3 plans and k=3 candidate models. Match paper settings where possible; document any deviation. Keep baseline and proposed improvement under matched budgets and splits.

## Required outputs
Save per-run records, aggregate mean and standard deviation, SR rubric evidence, task metric, NPS, CS, runtime, token/API cost if available, failure reason, and configuration. Include raw CSV plus a script that regenerates tables/figures.

## Comparisons and ablations
At minimum compare a faithful baseline against: no retrieval, one plan, no parallel execution, and no verification/repair where safe and meaningful. Add the proposed amelioration as a separate condition. Never fabricate missing results.
