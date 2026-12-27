"""Proposed improvement over the original notebook pipeline ("amelioration").

Three concrete upgrades on top of :mod:`src.model`:

1. **Planner** — the supervisor emits an explicit, auditable plan
   (target, task, ordered steps) instead of just picking a column.
2. **Evaluator** — development data is also checked against a *dummy*
   (majority-class / mean) baseline and for an overfitting gap
   (``train_score - validation_score``), producing ``checks``.
3. **Reviewer** — before approving the final test, the reviewer can
   *correct an overfit model* (route back to ``evaluation`` with a simpler
   estimator) or *reject* a model that is not better than the baseline.

This module patches :mod:`src.model` in place (:func:`apply`) and rebuilds the
LangGraph so the web server and the benchmark run the improved pipeline.
"""
from __future__ import annotations

from pydantic import BaseModel
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import cross_validate

from src import model as base
from backend import llm as llmmod  # noqa: F401  (kept for parity with the notebook)

MAX_REROUTES = base.P["max_reroutes"]   # tighter than the base pipeline


class Plan(BaseModel):
    target: str
    task: str
    steps: list[str]


class State(base.State, total=False):
    plan: dict
    checks: dict


_supervisor, _evaluation, _reviewer = base.supervisor, base.evaluation, base.reviewer
_State, _chain = base.State, list(base.chain)


def supervisor(s: base.State) -> dict:
    """Planner upgrade: pick the target/task, then emit an explicit plan."""
    out = _supervisor(s)
    plan = Plan(target=out["target"], task=out["task"],
                steps=["clean", "analyse", "features", "train", "tune", "evaluate", "review", "test", "report"])
    return out | {"plan": plan.model_dump(), "log": base.say(s | out, "planner", f"plan: {plan.task} on '{plan.target}'")}


def evaluation(s: base.State) -> dict:
    """Evaluator upgrade: baseline + overfitting checks, development data only."""
    out = _evaluation(s)
    X, _, y, _, cv, score = base.split(s)
    dummy = DummyClassifier(strategy="prior") if s["task"] == "classification" else DummyRegressor()
    run = lambda m: cross_validate(base.pipe(m), X, y, cv=cv, scoring=score, return_train_score=True)  # noqa: E731
    base_run, best_run = run(dummy), run(base.candidates(s["task"])[s["best"]].set_params(**s["params"]))
    c = {"baseline": float(base_run["test_score"].mean()),
         "validation": float(best_run["test_score"].mean()),
         "train": float(best_run["train_score"].mean())}
    c["beats_baseline"] = c["validation"] > c["baseline"] + base.P["baseline_margin"]
    c["gap"] = c["train"] - c["validation"]
    return out | {"checks": c, "log": base.say(s | out, "evaluator", str({k: round(float(v), 3) for k, v in c.items()}))}


def reviewer(s: base.State) -> dict:
    """Reviewer upgrade: can correct an overfit model or reject."""
    out = _reviewer(s)
    if out["route"] != "final_test":
        return out
    c, done = s["checks"], s.get("routed", [])
    simple = next(iter(base.candidates(s["task"])))
    if c["gap"] > base.P["gap_overfit_threshold"] and s["best"] != simple and "overfit" not in done and len(done) < MAX_REROUTES:
        why = f"overfitting (train minus validation = {c['gap']:.2f}); switching to {simple}"
        out |= {"route": "evaluation", "best": simple, "params": {}, "routed": done + ["overfit"]}
        verdict = "revise"
    elif not c["beats_baseline"]:
        why, verdict = "not better than the baseline: do not use this model", "reject"
    else:
        return out
    out["review"] = f"{verdict}: {why}"
    if out.get("decisions"):
        out["decisions"][-1] |= {"verdict": verdict, "next": out["route"], "reason": why}
    out["log"] = base.say(s | out, "reviewer", out["review"])
    return out


def apply() -> None:
    """Patch src.model with the improved agents and rebuild its LangGraph."""
    base.supervisor, base.evaluation, base.reviewer = supervisor, evaluation, reviewer
    # the graph schema must know about the new `plan` / `checks` keys,
    # otherwise LangGraph filters them out of the node updates
    base.State = State
    base.chain = [base.cleaning, base.eda, base.features, base.model_selection, base.planning,
                  base.tuning, evaluation, reviewer, base.final_test, base.narrative, base.report]
    base.build_graph()


def remove() -> None:
    """Restore the unimproved pipeline (the "before" side of the comparison)."""
    base.supervisor, base.evaluation, base.reviewer = _supervisor, _evaluation, _reviewer
    base.State, base.chain = _State, list(_chain)
    base.build_graph()


def build_graph():
    apply()
    return base._graph
