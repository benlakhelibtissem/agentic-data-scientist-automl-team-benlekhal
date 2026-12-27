"""Collect the row.json files of a study into raw.csv and summary tables.

    python scripts/summarise_ablation.py results/ablation/study
"""
import glob
import json
import os
import sys

import pandas as pd

out = sys.argv[1]
raw = pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(out, "runs", "*", "row.json"))])
raw = raw.sort_values(["dataset", "variant", "seed"])
raw.to_csv(os.path.join(out, "raw.csv"), index=False)
cols = ["SR", "NPS", "CS", "roc_auc", "precision", "recall", "f1", "seconds"]
for name, keys in (("by_dataset", ["dataset", "variant"]), ("by_variant", ["variant", "seed"])):
    t = raw.groupby(keys)[cols].mean()
    if name == "by_variant":   # spread of the all-dataset average across seeds
        t = t.groupby("variant").agg(["mean", "std"])
    else:
        t = raw.groupby(keys)[cols].agg(["mean", "std"])
    t.round(4).to_csv(os.path.join(out, f"summary_{name}.csv"))
    print(t.round(4).to_string() if name == "by_variant" else f"{len(raw)} runs; {int((raw.error != '').sum())} errors")
