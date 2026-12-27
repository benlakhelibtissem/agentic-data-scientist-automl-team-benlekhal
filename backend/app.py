"""Aster | AutoML Workspace — Flask backend.

Serves the compiled React interface (frontend/index.html) and the /api/*
endpoints that the interface calls. Runs the ameliorated LangGraph pipeline on
a background thread, streams live node status, stores runs in runs/ (SQLite +
artifacts) and answers questions through the Groq-backed Qwen model.

Start it from the project root::

    .venv\\Scripts\\python run_server.py          # or  python -m backend.app
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import uuid

import pandas as pd
from flask import Flask, request, jsonify, send_file, Response

from . import config, llm as llmmod, sandbox, tools
from src import model as modelmod
from src import amelioration

# ── build the improved LangGraph once at startup ───────────────────────────
amelioration.apply()
GRAPH = modelmod._graph

PAGE = open(os.path.join(config.ROOT, "frontend", "index.html"), encoding="utf-8").read()

logging.getLogger("werkzeug").setLevel(logging.ERROR)
plt_logger = logging.getLogger("matplotlib")
plt_logger.setLevel(logging.WARNING)

import matplotlib  # noqa: E402
matplotlib.use("Agg")

web = Flask(__name__, static_folder=os.path.join(config.ROOT, "frontend"), static_url_path="/static")
web.json.sort_keys = False
web.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024


@web.after_request
def _no_store_static(response):
    """Never cache the frontend assets — the SPA is rebuilt in place."""
    if request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response

RUNS: dict[str, dict] = {}
LOCK = threading.Lock()
modelmod.LOCK = LOCK

RUNS_DIR = os.path.join(config.ROOT, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)
DB = os.path.join(RUNS_DIR, "history.db")


def _runs_path(rid: str) -> str:
    return os.path.join(RUNS_DIR, rid)


def save(r: dict) -> None:
    with sqlite3.connect(DB) as db:
        db.execute("INSERT OR REPLACE INTO runs VALUES(?,?)", (r["id"], json.dumps(r)))


with sqlite3.connect(DB) as db:
    db.execute("CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, data TEXT)")
    for rid, data in db.execute("SELECT id,data FROM runs"):
        RUNS[rid] = json.loads(data)
        if RUNS[rid]["status"] == "processing":
            RUNS[rid]["status"] = "incomplete"


# ── background pipeline runner ─────────────────────────────────────────────
def work(rid: str, target: str = "") -> None:
    r = RUNS[rid]
    with LOCK:
        try:
            modelmod.RUN = _runs_path(rid)
            final = None
            text = ""
            for text, final in modelmod.pipeline_run(f"{modelmod.RUN}/data.csv", r["goal"], target):
                r["log"] = [x for x in text.split("\n") if x]
            if final is None:
                r["status"] = "needs_input"
                return
            y = modelmod.load("clean")[final["target"]]
            counts = (y.value_counts(bins=8, sort=False) if pd.api.types.is_numeric_dtype(y) and y.nunique() > 10
                      else y.value_counts().head(10))
            r.update({k: final[k] for k in ("target", "task", "best", "scores", "metrics", "narrative", "review",
                                             "checks", "params", "plan")},
                     distribution=[[str(k), int(v)] for k, v in counts.items()],
                     importance=modelmod.importances(), status="completed",
                     validation=final["validation"], decisions=final["decisions"],
                     business=json.load(open(f"{modelmod.RUN}/business.json")),
                     metric=modelmod.split(final)[-1],
                     warnings=json.load(open(f"{modelmod.RUN}/warnings.json")))
            if os.path.exists(f"{modelmod.RUN}/bundle.pkl"):
                r["inputs"] = joblib_load(f"{modelmod.RUN}/bundle.pkl")["dtypes"]
        except Exception as e:  # noqa: BLE001
            r.update(status="failed", error=str(e)[-500:])
        finally:
            r["steps"] = modelmod.STEPS.get(modelmod.RUN, [])
            save(r)


def joblib_load(path: str):
    import joblib
    return joblib.load(path)


def launch(rid: str, target: str = "") -> None:
    RUNS[rid]["status"] = "processing"
    modelmod.STEPS.pop(_runs_path(rid), None)
    save(RUNS[rid])
    threading.Thread(target=work, args=(rid, target), daemon=True).start()


# ── pages ──────────────────────────────────────────────────────────────────
@web.route("/")
def home():
    return Response(PAGE, mimetype="text/html", headers={"Cache-Control": "no-store"})


@web.errorhandler(404)
def not_found(e):
    if request.path.startswith("/api/"):
        return jsonify(error="Not found"), 404
    return Response(PAGE, mimetype="text/html")


@web.errorhandler(413)
def too_large(e):
    return jsonify(error="That file is larger than the 5 MB upload limit."), 413


@web.errorhandler(500)
def server_error(e):
    return jsonify(error="The server could not complete that request."), 500


# ── settings (Groq key + Qwen model, set from the interface) ───────────────
@web.get("/api/settings")
def get_settings():
    return jsonify(llmmod.get_settings())


@web.post("/api/settings")
def set_settings():
    body = request.json or {}
    key = str(body.get("api_key", "")).strip()
    model = str(body.get("model", "")).strip() or None
    msg = llmmod.clear_key() if not key else llmmod.set_config(api_key=key, model=model)
    payload = llmmod.get_settings()
    payload.update(ok=True, message=msg)
    return jsonify(payload)


# ── runs ───────────────────────────────────────────────────────────────────
@web.get("/api/runs")
def runs():
    return jsonify(list(RUNS.values())[::-1])


@web.post("/api/runs")
def create():
    f = request.files.get("file")
    goal = request.form.get("goal", "").strip()
    target = request.form.get("target", "").strip()   # optional pre-selected target column
    if not f or not goal:
        return jsonify(error="CSV and goal are required"), 400
    rid = uuid.uuid4().hex[:12]
    run_dir = _runs_path(rid)
    os.makedirs(run_dir, exist_ok=True)
    f.save(os.path.join(run_dir, "data.csv"))
    try:
        df = pd.read_csv(os.path.join(run_dir, "data.csv"))
    except Exception:  # noqa: BLE001
        return jsonify(error="Could not read that CSV"), 400
    profile = [[c, str(df[c].dtype), int(df[c].isna().sum()), int(df[c].nunique()),
                str(df[c].dropna().head(1).squeeze())] for c in df]
    RUNS[rid] = {"id": rid, "name": f.filename, "goal": goal, "profile": profile, "log": [], "chat": [],
                 "quality": modelmod.quality(df), "created": time.strftime("%Y-%m-%d %H:%M")}
    launch(rid, target)
    return jsonify(id=rid)


@web.get("/api/runs/<rid>")
def one(rid):
    if rid not in RUNS:
        return jsonify(error="Run not found"), 404
    r = RUNS[rid]
    # backfill the prediction-form inputs for runs created before the field existed
    if r.get("status") == "completed" and not r.get("inputs") and os.path.exists(f"{_runs_path(rid)}/bundle.pkl"):
        try:
            r["inputs"] = joblib_load(f"{_runs_path(rid)}/bundle.pkl")["dtypes"]
        except Exception:  # noqa: BLE001
            pass
    return jsonify({**r, "steps": modelmod.STEPS.get(_runs_path(rid), r.get("steps", []))})


@web.post("/api/runs/<rid>/predict")
def predict_route(rid):
    if rid not in RUNS or not os.path.exists(f"{_runs_path(rid)}/bundle.pkl"):
        return jsonify(error="No prediction model for this run"), 404
    try:
        f = request.files.get("file")
        new = pd.read_csv(f) if f else pd.DataFrame([request.json])
        if not len(new):
            raise ValueError("No rows to predict")
        out, notes = modelmod.predict_new(_runs_path(rid), new)
    except Exception as e:  # noqa: BLE001
        return jsonify(error=str(e)), 400
    out.to_csv(f"{_runs_path(rid)}/predictions.csv", index=False)
    return jsonify(columns=list(out.columns), rows=out.astype(object).fillna("").astype(str).values.tolist(),
                   total=len(out), notes=notes)


@web.delete("/api/runs/<rid>")
def delete_run(rid):
    """Permanently remove a run: history entry, in-memory dict and artifacts."""
    if rid not in RUNS:
        return jsonify(error="Run not found"), 404
    name = RUNS[rid].get("name", rid)
    RUNS.pop(rid, None)
    try:
        with sqlite3.connect(DB) as db:
            db.execute("DELETE FROM runs WHERE id=?", (rid,))
    except Exception:  # noqa: BLE001
        pass
    import shutil
    shutil.rmtree(_runs_path(rid), ignore_errors=True)
    modelmod.STEPS.pop(_runs_path(rid), None)
    return jsonify(ok=True, deleted=name)


@web.post("/api/runs/<rid>/resume")
def resume(rid):
    target = str((request.json or {}).get("target", "")).strip()
    if rid not in RUNS or not target:
        return jsonify(error="Choose a run and a target column."), 400
    launch(rid, target)
    return jsonify(ok=True)


@web.post("/api/runs/<rid>/ask")
def ask(rid):
    if rid not in RUNS:
        return jsonify(error="Run not found"), 404
    r, q = RUNS[rid], str((request.json or {}).get("question", "")).strip()[:500]
    if r.get("status") != "completed" or not q:
        return jsonify(error="Choose a completed run and type a question."), 400
    try:
        out = tools.ask_data(r, q, r.get("last_call"))
        if out["tool"] != "unsupported":
            r["last_call"] = {"tool": out["tool"], "columns": out["columns"], "question": q}
        who = "Qwen" if "Qwen's choice" in out["method"] else "rule-based fallback"
        a = out["text"] + f"\n[source: {who}; tool: {out['tool']}; {out['method']}. Numbers calculated by Python.]"
        chart, image = out["chart"], out["image"]
    except Exception as e:  # noqa: BLE001
        a, chart, image = f"I could not calculate that: {e}", None, None
    r["chat"] += [["user", q], ["assistant", a, chart, image]]
    save(r)
    return jsonify(ok=True)


@web.delete("/api/runs/<rid>/chat")
def clear_chat(rid):
    """Delete the questions and answers of one run; data, model and reports stay."""
    if rid not in RUNS:
        return jsonify(error="Run not found"), 404
    r = RUNS[rid]
    r["chat"] = []
    r.pop("last_call", None)   # so a follow-up cannot use a deleted question
    save(r)
    return jsonify(ok=True)


@web.get("/api/runs/<rid>/file/<name>")
def get_file(rid, name):
    if rid not in RUNS or name not in {"report.pdf", "business_report.pdf", "model.pkl", "bundle.pkl",
                                       "predictions.csv", "diagnostics.png", "eda.png", "corr.png",
                                       "cleaning.py", "training.py", "classes.txt"}:
        return jsonify(error="not found"), 404
    path = os.path.abspath(f"{_runs_path(rid)}/{name}")
    if not os.path.exists(path):
        return jsonify(error="That artifact has not been generated for this run yet."), 404
    return send_file(path)


if __name__ == "__main__":
    print(f"Starting Aster | AutoML Workspace on http://{config.HOST}:{config.PORT}")
    web.run(host=config.HOST, port=config.PORT, use_reloader=False, threaded=True)
