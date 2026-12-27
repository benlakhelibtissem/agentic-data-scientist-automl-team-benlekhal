"""Repeat the pipeline over seeds and variants on one or more datasets; report SR / NPS / CS.

    python scripts/run_ablation.py data/loan_default.csv:default [more.csv:target ...] --out results/ablation/study

Finished runs are skipped, so an interrupted study can be restarted with the same --out.
SR uses a project rubric, not the paper's. Retrieval uses the local notes and an empty case bank per run.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import pandas as pd  # noqa: E402

from backend import sandbox  # noqa: E402
from src import amelioration, model as base, planning  # noqa: E402

# name: (plan_count, retrieval)
VARIANTS = {"one_plan": (1, False), "no_retrieval": (3, False), "full": (3, True)}


def one(data: str, target: str, variant: str, seed: int, folder: str) -> dict:
    plans, retrieval = VARIANTS[variant]
    base.P.update(plan_count=plans, retrieval=retrieval, random_state_split=seed, tpe_seed=seed)
    base.RUN = folder
    os.makedirs(folder, exist_ok=True)
    planning.CASES = os.path.join(folder, "case_bank.json")
    start, final, error = time.time(), None, ""
    try:
        for _, state in base.pipeline_run(data, f"predict {target}", target):
            final = state or final
    except Exception as e:  # noqa: BLE001
        error = str(e)[:300]

    def read(name):
        path = os.path.join(folder, name)
        return json.load(open(path)) if os.path.exists(path) else {}

    scores, rap, metrics = read("paper_scores.json"), read("rap.json"), (final or {}).get("metrics") or {}
    return {"dataset": os.path.splitext(os.path.basename(data))[0], "variant": variant, "seed": seed,
            "SR": scores.get("SR", 0.0), "NPS": scores.get("NPS", 0.0), "CS": scores.get("CS", 0.0),
            **{k: metrics.get(k) for k in ("roc_auc", "precision", "recall", "f1")},
            "model": (final or {}).get("best"), "chosen_plan": rap.get("chosen"),
            "plans_tried": "|".join(p["plan"] for p in rap.get("plans", [])),
            "docker_runs": sandbox.RUNS["docker"], "seconds": round(time.time() - start, 1), "error": error}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+", help="path.csv:target_column")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join("results", "ablation", time.strftime("%Y%m%d_%H%M%S")))
    a = ap.parse_args()
    os.chdir(ROOT)
    amelioration.apply()
    for seed in range(42, 42 + a.seeds):
        for item in a.data:
            data, target = item.rsplit(":", 1)
            for variant in VARIANTS:
                folder = os.path.join(a.out, "runs", f"{os.path.splitext(os.path.basename(data))[0]}_{variant}_{seed}")
                done = os.path.join(folder, "row.json")
                if os.path.exists(done):
                    continue
                row = one(data, target, variant, seed, folder)
                json.dump(row, open(done, "w"))
                print(row["dataset"], variant, seed, row["roc_auc"], row["chosen_plan"], row["seconds"], row["error"], flush=True)


if __name__ == "__main__":
    main()
