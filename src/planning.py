"""Retrieval-augmented planning (a simplified form of RAP) on development data only.

1. Describe the task.  2. Retrieve similar knowledge and past cases.
3. Build P candidate plans.  4. Cross-validate every plan in parallel.  5. Keep the best, save all.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from sklearn.model_selection import cross_val_score

from src import model as base

KNOWLEDGE = os.path.join("configs", "knowledge.json")
CASES = os.path.join("results", "case_bank.json")
PLANS = {
    "standard": {"balanced": False, "indicator": False, "engineered": False, "why": "default preprocessing"},
    "balanced": {"balanced": True, "indicator": False, "engineered": False, "why": "class weights for an uncommon class"},
    "indicator": {"balanced": False, "indicator": True, "engineered": False, "why": "extra columns that mark missing values"},
    "engineered": {"balanced": False, "indicator": False, "engineered": True, "why": "log and pairwise-product features"},
    "balanced_engineered": {"balanced": True, "indicator": False, "engineered": True, "why": "class weights and engineered features"},
}


def settings() -> dict:
    return {"plans": int(base.P.get("plan_count", 3)), "retrieval": bool(base.P.get("retrieval", True))}


def read(path: str) -> list:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def profile(task: str, X: pd.DataFrame, y: pd.Series) -> dict:
    share = float(y.value_counts(normalize=True).min()) if task == "classification" else None
    num = X.select_dtypes("number")
    return {"numeric": num.shape[1], "skewed": bool((num.skew() > 1).any()),
            "task": task, "rows": len(X), "columns": X.shape[1], "missing": bool(X.isna().any().any()),
            "minority": share}


def retrieve(p: dict) -> list:
    """Knowledge notes whose conditions match, then the three most similar earlier cases."""
    tags = {p["task"]} | ({"missing"} if p["missing"] else set())
    if p["numeric"] >= 3:
        tags.add("numeric")
    if p["skewed"]:
        tags.add("skewed")
    if p["minority"] is not None and p["minority"] < .3:
        tags.add("imbalanced")
    notes = [{"source": n["source"], "plan": n["plan"], "text": n["text"], "relevance": n.get("weight", 1.0)}
             for n in read(KNOWLEDGE) if set(n["when"]) <= tags]

    def similarity(c: dict) -> float:
        rows = min(c["rows"], p["rows"]) / max(c["rows"], p["rows"])
        cols = min(c["columns"], p["columns"]) / max(c["columns"], p["columns"])
        bal = 1 - abs((c["minority"] or 0) - (p["minority"] or 0)) * 2
        return (rows + cols + max(bal, 0)) / 3

    cases = [c for c in read(CASES) if c["task"] == p["task"] and c["data_id"] != p["data_id"]]
    for c in sorted(cases, key=similarity, reverse=True)[:3]:
        notes.append({"source": f"case {c['data_id'][:8]} ({c['time']})", "plan": c["plan"],
                      "text": f"{c['model']} with plan '{c['plan']}' scored {c['score']:.3f} in cross-validation",
                      "relevance": round(similarity(c), 3)})
    return notes


def candidate_plans(p: dict, notes: list, count: int) -> list:
    """'standard' is always the baseline; the others are ordered by retrieved support."""
    support = {k: sum(n["relevance"] for n in notes if n["plan"] == k) for k in PLANS}
    others = [k for k in PLANS if k != "standard" and not (PLANS[k]["balanced"] and p["task"] != "classification")]
    others.sort(key=lambda k: -support[k])
    return ["standard", *others][:max(count, 1)]


def planning(s: dict) -> dict:
    path = f"{base.RUN}/rap.json"
    if os.path.exists(path):
        os.remove(path)
    Xtr, _, ytr, _, cv, score = base.split(s)
    cfg = settings()
    info = profile(s["task"], Xtr, ytr)
    info["data_id"] = str(int(pd.util.hash_pandas_object(base.load("feat"), index=False).sum()))
    notes = retrieve(info) if cfg["retrieval"] else []
    names = candidate_plans(info, notes, cfg["plans"])
    models = base.candidates(s["task"])

    def evaluate(name: str) -> dict:
        start, scores = time.time(), {}
        for model_name, m in models.items():
            pipeline = base.pipe(m, PLANS[name])
            scores[model_name] = float(cross_val_score(pipeline, Xtr, ytr, cv=cv, scoring=score).mean())
        best = max(scores, key=scores.get)
        return {"plan": name, "reason": PLANS[name]["why"], "scores": scores, "model": best,
                "score": scores[best], "seconds": round(time.time() - start, 1),
                "steps": ["prepare data: " + PLANS[name]["why"], "compare models", "tune", "validate", "test"]}

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        results = list(pool.map(evaluate, names))
    best = max(results, key=lambda r: r["score"])
    # a more complex plan must beat the standard one by a clear margin
    chosen = best if best["score"] > results[0]["score"] + 0.001 else results[0]
    rap = {"profile": info, "retrieved": notes, "plans": results, "chosen": chosen["plan"],
           "metric": score, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rap, f, indent=2)
    if cfg["retrieval"]:  # store development scores only, never test results
        cases = [c for c in read(CASES) if c["data_id"] != info["data_id"]]
        cases.append({**info, "plan": chosen["plan"], "model": chosen["model"], "score": chosen["score"], "time": rap["time"]})
        os.makedirs("results", exist_ok=True)
        with open(CASES, "w", encoding="utf-8") as f:
            json.dump(cases[-200:], f, indent=2)
    summary = ", ".join(f"{r['plan']}={r['score']:.4f}" for r in results)
    return {"scores": chosen["scores"], "best": chosen["model"],
            "log": base.say(s, "planning", f"{len(notes)} items retrieved; {summary} -> {chosen['plan']} / {chosen['model']}")}
