"""Reproduces the benchmark tables reported in the paper.

* :func:`run_benchmark` scores the development question set with two methods:
  the **keyword baseline** (v6, ``answer_question``) vs the **tool-based**
  improvement (:func:`backend.tools.ask_data`), and exports
  ``results/metrics.csv`` plus ``results/benchmark_dev_results.csv``.
* :func:`run_tests` runs the offline unit tests of the rule engine.
* :func:`run_independent` scores a separately-reviewed question set.

Run from the project root::

    .venv\\Scripts\\python -m src.baseline_eval
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import model as modelmod                       # noqa: E402
from backend import tools as toolmod                    # noqa: E402


# --------------------------------------------------------------------------
# unit tests (offline rules only; the LLM can vary)
# --------------------------------------------------------------------------
def run_tests() -> None:
    from src.model import DropLeaky, task_for, find_problem, effect_of
    from backend.sandbox import check
    from backend.tools import find_columns, plan, t_group, t_missing, t_outliers, valid_args

    d = pd.DataFrame({"plan": ["a", "a", "b"], "fee": [1.0, 3.0, 10.0], "churn": ["yes", "no", "yes"]})
    assert find_columns("average fee by plan", list(d)) == ["plan", "fee"]
    assert plan("any missing values?", d)["tool"] in toolmod.TOOLS
    assert t_group(d, d, {}, ["plan", "fee"])[1] == {"b": 10.0, "a": 2.0}
    assert t_missing(d, d, {}, [])[1] == {}
    assert t_outliers(d, d, {}, ["fee"])[1] == {"fee": 0}
    try:
        check("import os")
        raise AssertionError("sandbox allowed os")
    except ValueError:
        pass
    X = pd.DataFrame({"copy": [0, 1] * 20, "noise": list(range(40))})
    assert DropLeaky().fit(X, [0, 1] * 20).drop_ == ["copy"]
    dates = pd.DataFrame({"signup_date": pd.date_range("2024-01-01", periods=40).astype(str), "sales": range(40)})
    assert task_for(dates, "sales", "predict sales") == "regression"
    assert task_for(dates, "sales", "forecast next month sales") == "timeseries"
    s = {"target": "y", "task": "classification", "scores": {"a": .5}, "metrics": {"roc_auc": .5}, "validation": {"roc_auc": .5}}
    ok = pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]})
    assert find_problem(s, ok, ok)[0] == "model_selection"
    assert find_problem({**s, "routed": ["model_selection"]}, ok, ok)[0] is None
    assert find_problem(s, pd.concat([ok, ok]), ok)[0] == "cleaning"
    assert plan("average salary", d)["tool"] == "unsupported"
    assert plan("what about fee?", d, {"tool": "distribution", "columns": ["churn"]})["columns"] == ["fee"]
    assert not valid_args("group_mean", ["plan"], d) and not valid_args("distribution", ["nope"], d)
    assert find_columns("what is the average salary", ["a", "b"]) == [] and find_columns("what about b?", ["a", "b"]) == ["b"]
    two = pd.DataFrame({"monthly_charges": [1.0, 2.0], "total_charges": [3.0, 4.0]})
    assert "Which column" in plan("average charges", two)["clarify"]
    assert plan("distribution of monthly charges", two)["columns"] == ["monthly_charges"]
    assert plan("should we raise fees next month?", d)["tool"] == "unsupported"
    prev = {"tool": "group_mean", "columns": ["plan", "fee"]}
    assert plan("and fee?", d, prev)["tool"] == "group_mean"
    e = {"data_hash": 1, "rows": 1, "features": [], "models": [], "validation": {}}
    assert effect_of(e, {**e, "rows": 2}) == "rows: 1 -> 2" and effect_of(e, e).startswith("NO EFFECT")
    f = pd.DataFrame({"c": [1]})
    assert plan("Which values are most correlated with fee?", d)["tool"] == "correlation"
    print("All tests passed")


def run_all_tests() -> None:
    """Run the rule tests with the LLM disabled (its answers can vary)."""
    old = modelmod.RUN
    try:
        run_tests()
    finally:
        modelmod.RUN = old


# --------------------------------------------------------------------------
# benchmark machinery
# --------------------------------------------------------------------------
def found_in(g, text: str) -> bool:
    """Whole-token match, so 5 does not match 50."""
    return re.search(rf"(?<![\w.]){re.escape(str(g))}(?!\w|\.\d)", text) is not None


def wilson(p: float, n: int, z: float = 1.96) -> str:
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5) / (1 + z * z / n)
    return f"{mid - half:.2f} to {mid + half:.2f}"


def value_checks(r: dict, df: pd.DataFrame, raw: pd.DataFrame) -> dict:
    """Gold values computed here with pandas and compared with the tool's structured output."""
    gold = {"Which columns have the most missing values?": {k: v for k, v in raw.isna().sum().items() if v},
            "What are the most common contract types?": df.contract_type.value_counts().head(5).to_dict(),
            "Compare average monthly charges by contract type": df.groupby("contract_type").monthly_charges.mean().round(2).to_dict()}
    out = {q: toolmod.ask_data(r, q)["chart"] for q in gold}
    return {q: bool(out[q]) and dict(out[q]).keys() == {str(k) for k in g}
            and all(abs(dict(out[q])[str(k)] - v) < .01 for k, v in g.items()) for q, g in gold.items()}


def score_human(path: str = "results/benchmark_dev_review.csv") -> str:
    """After people fill human_correct with 1 or 0."""
    x = pd.read_csv(path).dropna(subset=["human_correct"])
    if x.empty:
        return "No human grades filled in yet."
    return str(x.groupby("method").human_correct.agg(["mean", "size"]))


def run_benchmark(questions: str | None = None, results_dir: str = "results") -> pd.DataFrame:
    """Score the development set with baseline_v6 vs tool_based; export tables.

    Returns the raw per-question frame. ``metrics.csv`` (method-level summary)
    and ``benchmark_dev_results.csv`` (per-question) are written to results/.
    """
    global pipeline
    os.makedirs(results_dir, exist_ok=True)
    # RUN is shared with the web app, so hold its lock while this pipeline reads/writes runs/benchmark
    with modelmod.LOCK or contextlib.nullcontext():
        os.makedirs("runs/benchmark", exist_ok=True)
        modelmod.RUN = "runs/benchmark"
        s = None
        for _, st in modelmod.pipeline_run("data/customer_churn.csv", "predict churn"):
            s = st
        r = {**s, "folder": modelmod.RUN, "importance": modelmod.importances(),
             "metric": modelmod.split(s)[-1], "warnings": []}
        df = modelmod.load("clean")
        raw = modelmod.load("raw")
    miss = str(int(raw.satisfaction_score.isna().sum()))
    top = df.contract_type.value_counts().idxmax()
    mean = f"{df.monthly_charges.mean():.2f}"
    by = f"{df.groupby('contract_type').monthly_charges.mean().max():.2f}"
    cases = [  # question, expected tool, strings a correct answer must contain
        ("Which columns have the most missing values?", "missing", ["satisfaction_score", miss]),
        ("Are any values blank?", "missing", [miss]),
        ("Show the distribution of monthly charges", "distribution", [mean]),
        ("What is the typical monthly charge?", "distribution", [mean]),
        ("What are the most common contract types?", "value_counts", [top]),
        ("Compare average monthly charges by contract type", "group_mean", [by]),
        ("What differs between churned and retained customers?", "compare_target", ["contract_type"]),
        ("Which factors are associated with churn?", "compare_target", ["tenure_months"]),
        ("Which numerical features are most correlated with churn?", "correlation", ["tenure_months"]),
        ("Find unusual observations", "outliers", ["monthly_charges"]),
        ("How many rows and duplicates are there?", "summary", [str(len(raw))]),
        ("Which features contributed most to the model?", "importance", [next(iter(r["importance"]))]),
        ("How accurate is the model?", "model", [str(r["metrics"]["accuracy"])]),
        ("What will the weather be tomorrow?", "unsupported", ["can't answer"]),
        ("Who is the president of France?", "unsupported", ["can't answer"])]
    source = "DEVELOPMENT set (written by the developer; not evidence of general accuracy)"
    if questions and os.path.exists(questions):   # columns: question, expected_tool, expected_values (separated by ;)
        ext = pd.read_csv(questions, dtype=str).fillna("")
        source = "external file"
        cases = [(a, b, [v.strip() for v in c.split(";") if v.strip()])
                 for a, b, c in ext[["question", "expected_tool", "expected_values"]].values]
    json.dump({k: r[k] for k in ("target", "task", "metric", "metrics", "scores", "importance", "warnings")},
              open(f"{modelmod.RUN}/record.json", "w"))

    def baseline(q):
        a = toolmod.answer_question(r, q)
        tool = ("unsupported" if a.startswith("I can't") else "correlation" if a.startswith("Correlations") else
                "compare_target" if a.startswith("Overall") else "model" if "cross-validation" in a else
                "distribution" if ": mean" in a else "value_counts")
        return tool, a

    def improved(q):
        out = toolmod.ask_data(r, q)
        return out["tool"], out["text"]

    rows = []
    for name, method in (("baseline_v6", baseline), ("tool_based", improved)):
        for q, expected, gold in cases:
            start = time.perf_counter()
            error = False
            try:
                tool, text = method(q)
            except Exception as e:  # noqa: BLE001
                tool, text, error = "error", str(e), True
            error = error or text.startswith("I could not")
            rows.append({"answer": text, "method": name, "question": q, "expected": expected, "tool": tool,
                         "tool_correct": tool == expected,
                         "answer_correct": not error and (tool == "unsupported") == (expected == "unsupported")
                         and all(found_in(g, text) for g in gold),
                         "answered_unanswerable": expected == "unsupported" and tool != "unsupported",
                         "error": error, "seconds": round(time.perf_counter() - start, 4)})
    res = pd.DataFrame(rows)
    os.makedirs(results_dir, exist_ok=True)
    res.to_csv(f"{results_dir}/benchmark_dev_results.csv", index=False)
    res[["method", "question", "answer"]].assign(human_correct="").to_csv(f"{results_dir}/benchmark_dev_review.csv", index=False)
    if source.startswith("DEV"):
        print("Structured value checks (tool method):", value_checks(r, df, raw))
    summary = res.groupby("method")[["tool_correct", "answer_correct", "answered_unanswerable", "error", "seconds"]].mean().round(3)
    for col in ("tool_correct", "answer_correct"):
        summary[col + "_95ci"] = [wilson(p, len(cases)) for p in summary[col]]
    print(f"{len(cases)} questions, {source}")
    summary.to_csv(f"{results_dir}/metrics.csv")
    summary.to_json(f"{results_dir}/benchmark_dev_summary.json", orient="index")
    from backend import llm as llmmod
    print("LLM used:", llmmod.is_configured())
    print(summary.T)
    return res


# --------------------------------------------------------------------------
# independent benchmark (separate from the development set)
# --------------------------------------------------------------------------
def run_independent(path: str = "results/benchmark_independent.csv", results_dir: str = "results") -> pd.DataFrame | None:
    df = pd.read_pickle("runs/benchmark/clean.pkl")
    df.head(10).to_csv(f"{results_dir}/benchmark_data_sample.csv", index=False)
    cols = ["question", "expected_tool", "expected_expression", "author", "reviewer"]
    os.makedirs(results_dir, exist_ok=True)
    if not os.path.exists(path):
        kinds = ["missing values", "distribution", "correlation", "group comparison", "outliers",
                 "feature importance", "model results", "ambiguous request", "unsupported"]
        pd.DataFrame([{**dict.fromkeys(cols, ""), "category": k} for k in kinds for _ in range(3)],
                     columns=["category"] + cols).to_csv(path, index=False)
    q = pd.read_csv(path, dtype=str).fillna("")
    q = q[(q.question != "") & (q.author != "") & (q.reviewer != "") & (q.author != q.reviewer)]
    if q.empty:
        print("Independent benchmark NOT RUN: no reviewed questions yet.")
        return None
    r = {**json.load(open("runs/benchmark/record.json")), "folder": "runs/benchmark"}
    rows = []
    for x in q.itertuples():
        for method in ("baseline_v6", "current"):
            start = time.perf_counter()
            error = False
            tool, text, data = None, "", None
            try:
                if method == "current":
                    out = toolmod.ask_data(r, x.question)
                    tool, text, data = out["tool"], out["text"], dict(out["chart"] or [])
                else:
                    text = toolmod.answer_question(r, x.question)
            except Exception as e:  # noqa: BLE001
                error, text = True, str(e)
            refused = text.startswith(("I can't", "Which column"))
            correct = refused
            if x.expected_expression:
                gold = eval(x.expected_expression, {"df": df, "pd": pd, "np": np, "metrics": r["metrics"], "importance": r["importance"]})  # noqa: S307 — trusted reviewed file
                if isinstance(gold, pd.Series):
                    gold = gold.to_dict()
                if isinstance(gold, dict):
                    correct = bool(data) and all(str(k) in data and abs(data[str(k)] - abs(v)) < .01 for k, v in gold.items()) if method == "current" else None
                elif isinstance(gold, (int, float, np.number)):
                    correct = not refused and any(found_in(v, text) for v in (f"{gold:.2f}", f"{gold:g}"))
                else:
                    correct = str(gold) in text
            rows.append({"chosen_by": "Qwen" if method == "current" and data is not None and "Qwen" in out["method"] else "rules",
                         "method": method, "question": x.question, "expected": x.expected_tool, "tool": tool,
                         "tool_correct": None if tool is None else tool == x.expected_tool,
                         "answer_correct": None if error else correct,
                         "answered_unanswerable": x.expected_tool == "unsupported" and not refused,
                         "error": error, "seconds": round(time.perf_counter() - start, 4), "answer": text, "human_correct": ""})
    res = pd.DataFrame(rows)
    res.to_csv(f"{results_dir}/benchmark_independent_results.csv", index=False)
    print(res.groupby("method")[["tool_correct", "answer_correct", "answered_unanswerable", "error", "seconds"]].mean(numeric_only=False))
    return res


# --------------------------------------------------------------------------
# before/after (amelioration) and ablation, one fresh process per run
# --------------------------------------------------------------------------
VARIANTS = {   # name: (use amelioration, pipeline overrides)
    "base": (False, {}),
    "ameliorated": (True, {}),
    "no_tuning": (True, {"n_trials": 0}),
    "no_threshold_search": (True, {"threshold_grid": [0.5, 0.5, 1]}),
    "no_leakage_filter": (True, {"leakage_corr_threshold": 2.0}),
}


def make_stress_data(folder: str) -> dict:
    """Small synthetic failure cases (seeded). Returns {name: (path, goal)}."""
    rng = np.random.default_rng(modelmod.CFG["project"]["seed"])

    def frame(rows: int, cols: int) -> pd.DataFrame:
        return pd.DataFrame(rng.normal(size=(rows, cols)), columns=[f"x{i}" for i in range(cols)])

    noise = frame(400, 8)                      # labels unrelated to the features
    noise["label"] = rng.integers(0, 2, len(noise))
    wide = frame(120, 60)                      # many features, few rows
    wide["label"] = (wide.x0 + rng.normal(scale=2, size=len(wide)) > 0).astype(int)
    leaky = frame(600, 6)                      # one column is a near copy of the target
    leaky["label"] = (leaky.x0 + rng.normal(scale=1.5, size=len(leaky)) > 0).astype(int)
    leaky["recorded_after"] = leaky.label + rng.normal(scale=.01, size=len(leaky))
    os.makedirs(folder, exist_ok=True)
    out = {}
    for name, df in (("stress_noise", noise), ("stress_wide", wide), ("stress_leaky", leaky)):
        df.to_csv(f"{folder}/{name}.csv", index=False)
        out[name] = (f"{folder}/{name}.csv", "predict label")
    return out


def run_one(variant: str, path: str, goal: str) -> dict:
    """One pipeline run with its latency and peak memory."""
    import threading
    import psutil
    from backend import llm as llmmod
    from src import amelioration

    improved, overrides = VARIANTS[variant]
    modelmod.P.update(overrides)
    modelmod.DropLeaky.threshold = modelmod.P["leakage_corr_threshold"]
    amelioration.apply() if improved else amelioration.remove()
    modelmod.RUN = f"runs/eval/{variant}/{os.path.splitext(os.path.basename(path))[0]}"
    os.makedirs(modelmod.RUN, exist_ok=True)

    me, peak, stop = psutil.Process(), [0], threading.Event()

    def watch():   # this process plus the sandbox subprocesses
        while not stop.is_set():
            total = 0
            for p in [me, *me.children(recursive=True)]:
                try:
                    total += p.memory_info().rss
                except psutil.Error:
                    pass
            peak[0] = max(peak[0], total)
            stop.wait(.05)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    start, final = time.perf_counter(), None
    for _, final in modelmod.pipeline_run(path, goal):
        pass
    seconds = time.perf_counter() - start
    stop.set()
    watcher.join()
    m = final["metrics"]
    return {"variant": variant, "rows": len(modelmod.load("clean")), "model": final["best"],
            "cv_score": round(final["validation"].get("roc_auc", final["validation"].get("r2", np.nan)), 4),
            "test_roc_auc": m.get("roc_auc"), "test_f1": m.get("f1"), "test_accuracy": m.get("accuracy"),
            "review": final["review"], "seconds": round(seconds, 2), "peak_memory_mb": round(peak[0] / 2**20),
            "llm_ok_calls": llmmod.CALLS["ok"], "llm_failed_calls": llmmod.CALLS["failed"]}


def run_comparison(results_dir: str = "results") -> None:
    """results/before_after.csv and results/ablation.csv."""
    import subprocess
    datasets = {os.path.splitext(os.path.basename(d["path"]))[0]: (d["path"], d["goal"])
                for d in modelmod.CFG["evaluation"]["datasets"]}
    datasets |= make_stress_data("runs/eval/data")
    os.makedirs(results_dir, exist_ok=True)
    rows = []
    for name, (path, goal) in datasets.items():
        for variant in VARIANTS:
            print(f"running {variant:<20} on {name}", flush=True)
            p = subprocess.run([sys.executable, "-m", "src.baseline_eval", "--one", variant, path, goal],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            if p.returncode:
                raise RuntimeError(f"{variant} on {name} failed:\n{p.stderr[-1500:]}")
            line = next(x for x in p.stdout.splitlines() if x.startswith("RESULT "))
            rows.append({"dataset": name, **json.loads(line[7:])})
    res = pd.DataFrame(rows)
    res[res.variant.isin(["base", "ameliorated"])].to_csv(f"{results_dir}/before_after.csv", index=False)
    res[res.variant != "base"].to_csv(f"{results_dir}/ablation.csv", index=False)
    print(res.drop(columns=["rows"]).to_string(index=False))
    if not res.llm_ok_calls.sum():
        print("\nWARNING: no successful LLM call. These numbers describe offline rule mode only.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        print("RESULT " + json.dumps(run_one(*sys.argv[2:5])))
    else:
        from src import amelioration
        amelioration.apply()   # the question benchmark reports on the improved pipeline
        run_all_tests()
        run_benchmark()
        run_comparison()
