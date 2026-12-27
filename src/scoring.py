"""SR, NPS and CS.

NPS and CS follow the benchmark protocol in docs/09. The SR grades below are a PROJECT rubric,
not the paper's: say so in any report.
"""


def success_rate(completed: bool, has_model: bool, has_outputs: bool, beats_baseline: bool) -> float:
    if not completed:
        return 0.0
    if not has_model:
        return 0.25
    if not has_outputs:
        return 0.5
    return 1.0 if beats_baseline else 0.75


def nps(metrics: dict | None) -> float:
    """F1 for classification (as in the project report), 1/(1+RMSE) for regression."""
    if not metrics:
        return 0.0
    if "f1" in metrics:
        return float(metrics["f1"])
    return 1 / (1 + float(metrics["rmse"]))


def cs(sr: float, score: float) -> float:
    return 0.5 * sr + 0.5 * score
