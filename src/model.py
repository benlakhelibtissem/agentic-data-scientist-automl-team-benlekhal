"""Core multi-agent AutoML model.

Commented port of the notebook's LangGraph pipeline:

* a **supervisor / planner** agent picks the target column and the task type,
* a **cleaning** agent cleans the data in a sandbox,
* an **EDA** agent draws target / feature / correlation plots,
* a **features** agent drops identifiers and (for time series) builds lags,
* a **model_selection** agent proposes 4 candidate estimators (sklearn/XGBoost),
* a **tuning** agent optimises hyper-parameters with Optuna,
* an **evaluation** agent scores development data with out-of-fold predictions,
* a **reviewer** agent decides to revise / warn / approve,
* a **final_test** agent scores the untouched test set,
* a **narrative + report** agent writes the summary and the PDF reports.

Paper (AutoML-Agent) equations and where they are covered here:
  Eq. 1, P plans from retrieval-augmented planning -> src/planning.py planning() (simplified)
  Eq. 2, per-agent plan decomposition -> not reproduced; fixed graph nodes are used instead
  Eq. 3, CS = 0.5*SR + 0.5*NPS -> src/scoring.py success_rate(), nps(), cs()

Equations that appear in the paper / notebook are referenced in the comments:
the logistic churn simulator (cell "Sample data"), the leakage filter
(correlation > 0.98, ``L_1`` filter), optimal-threshold search, and the
cross-validation equations in :func:`evaluation`.

The LLM dependency is injected: all ``chat / llm / write_text / write_code``
calls go through :mod:`backend.llm` (Groq + Qwen) and fall back to the
deterministic rules in this module when no API key is configured.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import warnings
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import joblib
import optuna

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector as sel
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict, StratifiedKFold, KFold, TimeSeriesSplit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from sklearn import metrics as M
from xgboost import XGBClassifier, XGBRegressor

from src.features import Engineer
from src.scoring import cs, nps, success_rate
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

# repo-root imports (project is run from project-reproduction-teamX/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend import llm as llmmod, sandbox as sandboxmod  # noqa: E402
from backend.config import CFG  # noqa: E402

P: dict = CFG["pipeline"]   # every value below comes from configs/default.yaml


def threshold_grid() -> np.ndarray:
    """Decision thresholds searched for binary classification."""
    start, stop, points = P["threshold_grid"]
    return np.linspace(start, stop, int(points))

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# --------------------------------------------------------------------------
# global execution context (a single pipeline runs at a time, guarded by a lock)
# --------------------------------------------------------------------------
RUN: str = "runs/active"
STEPS: dict[str, list[dict]] = {}
LOCK: Any = None   # assigned by the Flask layer (threading.Lock)


# --------------------------------------------------------------------------
# LangGraph state
# --------------------------------------------------------------------------
class State(TypedDict, total=False):
    path: str
    goal: str
    target: str
    task: str
    confidence: float
    log: list
    metrics: dict
    scores: dict
    best: str
    params: dict
    narrative: str
    route: str
    routed: list
    decisions: list
    validation: dict
    exclude: list
    review: str
    feedback: str
    retries: int


def say(s: dict, agent: str, msg: str) -> list:
    print(f"[{agent}] {msg}")
    return s.get("log", []) + [f"{agent}: {msg}"]


def load(name: str) -> Any:
    return pd.read_pickle(f"{RUN}/{name}.pkl")


# --------------------------------------------------------------------------
# task detection (Eq. 1 of the notebook: rule-based routing)
# --------------------------------------------------------------------------
def task_for(df: pd.DataFrame, target: str, goal: str = "") -> str:
    """Classification / regression / timeseries, from the goal and the target."""
    asks = re.search(r"forecast|time.?series|over time|next (day|week|month|quarter|year)|future", goal.lower())
    dated = any("date" in c.lower() and pd.to_datetime(df[c], errors="coerce", format="mixed").nunique() > .8 * len(df) for c in df)
    if asks and dated and pd.to_numeric(df[target].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce").notna().mean() > .9:
        return "timeseries"
    y = df[target].dropna()
    as_number = pd.to_numeric(y.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    return "regression" if as_number.notna().mean() > .9 and y.nunique() > 10 else "classification"


def pick_target(goal: str, cols: list[str]) -> str:
    """Find the goal's target column by name matching."""
    text = re.sub(r"[`'\"*]", "", goal.lower().replace("_", " "))
    names = {c.lower().replace("_", " "): c for c in cols}
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    for pat in (rf"target(?: variable| column)?\s*(?:is|=|:)\s*({alt})(?![a-z0-9])",
                rf"\bpredict(?:ing)?\s+(?:\w+\s+){{0,3}}?({alt})(?![a-z0-9])"):
        m = re.search(pat, text)
        if m:
            return names[m.group(1)]
    hits = [c for n, c in names.items() if re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", text)]
    return hits[0] if len(hits) == 1 else ""


# --------------------------------------------------------------------------
# supervisor + human escalation
# --------------------------------------------------------------------------
def supervisor(s: State) -> dict:
    df = pd.read_csv(s["path"])
    df.to_pickle(f"{RUN}/raw.pkl")
    hit = s.get("target") or pick_target(s["goal"], list(df.columns))
    if hit not in df.columns:   # ask the LLM only when the goal names no column
        hit = str(llmmod.llm(f"Goal: {s['goal']}. Columns: {list(df.columns)}. Which column should be predicted? "
                             "Key: target (exactly one of the columns).", {"target": ""})["target"])
    found = hit in df.columns
    task = task_for(df, hit, s["goal"]) if found else "unknown"
    if found:
        y = df.drop_duplicates()[hit].dropna().astype(str).str.strip().str.lower()
        if len(y) < P["min_rows_validation"]:
            raise ValueError(f"Only {len(y)} usable rows: too few to validate a model (need at least {P['min_rows_validation']}).")
        if task == "classification" and (y.nunique() < 2 or y.value_counts().min() < P["min_class_count"]):
            raise ValueError(f"Target '{hit}' needs at least 2 classes with {P['min_class_count']}+ rows each: {y.value_counts().to_dict()}")
    return {"target": hit, "task": task, "confidence": 0.9 if found else 0.2, "retries": 0,
            "log": say(s, "supervisor", f"{task} on '{hit}'")}


def escalate(s: State) -> dict:
    cols = list(load("raw").columns)
    ans = interrupt({"question": f"Which column should I predict? Available: {cols}. Note: {s.get('feedback', '')}"})
    if ans not in cols:
        raise ValueError(f"Unknown column: {ans}")
    return {"target": ans, "task": task_for(load("raw"), ans, s["goal"]), "confidence": 1.0,
            "log": say(s, "human", f"target = {ans}")}


# --------------------------------------------------------------------------
# cleaning / EDA / features agents
# --------------------------------------------------------------------------
def cleaning(s: State) -> dict:
    from io import StringIO
    df = load("raw")

    def run(code: str) -> pd.DataFrame:
        out = pd.read_csv(StringIO(sandboxmod.execute(code, {"df": df}, "out.csv", "df.to_csv(OUT, index=False)")))
        if s["target"] not in out or len(out.drop_duplicates()) < len(df.drop_duplicates()):
            raise ValueError("lost the target or too many rows")
        return out

    if "cleaning" in s.get("routed", []):
        out, code = run(sandboxmod.DEFAULT_CLEAN), sandboxmod.DEFAULT_CLEAN   # review retry: trusted code
    else:
        out, code = llmmod.write_code(
            f"Clean the pandas DataFrame `df` in place or reassign it. Keep column names, do not impute, no file access. "
            f"Target: {s['target']}. dtypes: {df.dtypes.astype(str).to_dict()}. Sample: {df.head(8).to_dict('records')}",
            sandboxmod.DEFAULT_CLEAN, run)
    out = sandboxmod.sandbox_normalise(out)
    if "cleaning" in s.get("routed", []):
        out = out.drop(columns=[c for c in out if c != s["target"] and out[c].nunique() <= 1]).drop_duplicates()
    out = sandboxmod.parse_dates(out).dropna(subset=[s["target"]]).reset_index(drop=True)
    out.to_pickle(f"{RUN}/clean.pkl")
    open(f"{RUN}/cleaning.py", "w").write(code)
    return {"log": say(s, "cleaning", f"{len(df)} -> {len(out)} rows")}


def eda(s: State) -> dict:
    df, t = load("clean"), s["target"]

    # NumPy/Matplotlib histogram and correlation operations can fail on bool
    # arrays because subtraction is not defined for NumPy boolean values.
    # Convert boolean features to 0/1 for EDA only; the modelling data stays unchanged.
    num = df.select_dtypes(include=["number"]).copy()
    bool_cols = df.select_dtypes(include=["bool"]).columns
    for col in bool_cols:
        num[col] = df[col].astype("int8")

    # The target may itself be boolean (e.g. True/False response labels).
    # Plot a numeric representation without changing the stored target.
    target_plot = df[t].astype("int8") if pd.api.types.is_bool_dtype(df[t]) else df[t]

    plt = __import__("matplotlib.pyplot", fromlist=["pyplot"])
    plt.figure(figsize=(6, 3.5))
    target_plot.hist(bins=20)
    plt.title(f"Target: {t}")
    plt.tight_layout()
    plt.savefig(f"{RUN}/target.png", dpi=120)
    plt.close()

    if num.shape[1]:
        num.hist(figsize=(9, 6), bins=20)
        plt.tight_layout()
        plt.savefig(f"{RUN}/eda.png", dpi=120)
        plt.close()

        corr = num.corr()
        plt.figure(figsize=(6, 5))
        plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar()
        plt.xticks(range(num.shape[1]), num.columns, rotation=90)
        plt.yticks(range(num.shape[1]), num.columns)
        plt.tight_layout()
        plt.savefig(f"{RUN}/corr.png", dpi=120)
        plt.close()
    else:
        # Keep report generation working for datasets with no numeric features.
        for filename, title in (("eda.png", "No numeric features"), ("corr.png", "No numeric features")):
            plt.figure(figsize=(6, 4))
            plt.text(0.5, 0.5, title, ha="center", va="center")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(f"{RUN}/{filename}", dpi=120)
            plt.close()

    return {"log": say(s, "eda", f"missing: {df.isna().sum()[lambda x: x > 0].to_dict()}")}


def features(s: State) -> dict:
    df, t = load("clean"), s["target"]
    dropped = []
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if s["task"] == "timeseries" and dates:
        df = df.sort_values(dates[0]).reset_index(drop=True)
        base = df.select_dtypes("number")
        lags = {f"{c}_lag{k}": base[c].shift(k) for c in base for k in (1, 2, 5)}
        df = pd.DataFrame({**lags, t: df[t]}).iloc[5:]   # past values only
    else:
        ids = [c for c in df.columns if c != t and (c in dates or (not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > .5 * len(df)))]
        df = df.drop(columns=ids)
        dropped += ids
    # factorize a categorical target for leakage filtering
    if not pd.api.types.is_numeric_dtype(df[t]):
        pd.Series(pd.factorize(df[t], sort=True)[0], index=df.index)
    excluded = [c for c in s.get("exclude", []) if c in df and c != t]   # set by the reviewer
    df.drop(columns=excluded).to_pickle(f"{RUN}/feat.pkl")
    return {"log": say(s, "features", f"dropped ids {dropped}, excluded by review {excluded}; leakage filter runs inside each fold")}


# --------------------------------------------------------------------------
# modelling core (src/model.py: the paper's model-building equations)
# --------------------------------------------------------------------------
CLASSES = {c.__name__: c for c in [LogisticRegression, Ridge, RandomForestClassifier, RandomForestRegressor,
                                   GradientBoostingClassifier, GradientBoostingRegressor,
                                   DecisionTreeClassifier, DecisionTreeRegressor, XGBClassifier, XGBRegressor]}

SEED = P["random_state_model"]
DEFAULT_MODELS = {
    "classification": """from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
models = {"LogisticRegression": LogisticRegression(max_iter=2000),
 "RandomForest": RandomForestClassifier(random_state=__SEED__),
 "GradientBoosting": GradientBoostingClassifier(random_state=__SEED__),
 "XGBoost": XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05)}""",
    "regression": """from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
models = {"Ridge": Ridge(), "RandomForest": RandomForestRegressor(random_state=__SEED__),
 "GradientBoosting": GradientBoostingRegressor(random_state=__SEED__), "XGBoost": XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.05)}"""}
DEFAULT_MODELS = {k: v.replace("__SEED__", str(SEED)) for k, v in DEFAULT_MODELS.items()}

HARNESS = """
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector as sel
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, TimeSeriesSplit
res = {}
for name, m in models.items():
    pre = ColumnTransformer([("num", Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]), sel(dtype_include="number")),
        ("cat", Pipeline([("i",SimpleImputer(strategy="most_frequent")),("o",OneHotEncoder(handle_unknown="ignore"))]), sel(dtype_exclude="number"))])
    score = cross_val_score(Pipeline([("leak",DropLeaky()),("pre",pre),("model",m)]), X, y.iloc[:,0], cv=CV, scoring=SCORE).mean()
    params = {k:v for k,v in m.get_params().items() if isinstance(v,(str,int,float,bool)) and v==v}
    res[name] = {"score":float(score), "cls":type(m).__name__, "params":params}
json.dump(res, open(OUT,"w"))
"""

LEAK_SRC = """
from sklearn.base import BaseEstimator, TransformerMixin
class DropLeaky(BaseEstimator, TransformerMixin):
    threshold = __THRESHOLD__
    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.drop_ = [c for c in X.select_dtypes("number") if "_lag" not in c and abs(X[c].corr(y)) > self.threshold]
        return self
    def transform(self, X): return X.drop(columns=self.drop_)
"""


def leak_source() -> str:
    return LEAK_SRC.replace("__THRESHOLD__", str(P["leakage_corr_threshold"]))


exec(leak_source())  # noqa: S102 — scoped to the sandbox's own namespace (also executed inside each fold)


def split(s: State):
    """Development/test split + cross-validation (sizes and seeds from the config). Test data is never used by any decision."""
    df = load("feat")
    X, y = df.drop(columns=s["target"]), df[s["target"]]
    if s["task"] == "classification":
        y = pd.Series(LabelEncoder().fit_transform(y), index=y.index)
        return (*train_test_split(X, y, test_size=P["test_size"], stratify=y, random_state=P["random_state_split"]),
                StratifiedKFold(P["cv_folds"], shuffle=True, random_state=P["random_state_split"]),
                "roc_auc" if y.nunique() == 2 else "f1_macro")
    if s["task"] == "timeseries":
        k = int((1 - P["test_size"]) * len(X))
        return X[:k], X[k:], y[:k], y[k:], TimeSeriesSplit(P["cv_folds"]), "neg_root_mean_squared_error"
    return (*train_test_split(X, y.astype(float), test_size=P["test_size"], random_state=P["random_state_split"]),
            KFold(P["cv_folds"], shuffle=True, random_state=P["random_state_split"]), "r2")


def pipe(model: Any, plan: dict | None = None) -> Pipeline:
    """Median/std scaler for numbers, most-frequent + one-hot for categories,
    with the leakage filter running inside each fold (train-time only)."""
    if plan is None:  # use the plan chosen for this run, if any
        plan = {}
        if os.path.exists(f"{RUN}/rap.json"):
            from src.planning import PLANS
            with open(f"{RUN}/rap.json", encoding="utf-8") as f:
                plan = PLANS[json.load(f)["chosen"]]
    if plan.get("balanced") and "class_weight" in model.get_params():
        model = clone(model).set_params(class_weight="balanced")
    pre = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median", add_indicator=plan.get("indicator", False))), ("s", StandardScaler())]), sel(dtype_include="number")),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore"))]), sel(dtype_exclude="number"))])
    extra = [("features", Engineer())] if plan.get("engineered") else []
    return Pipeline([("leak", DropLeaky()), *extra, ("pre", pre), ("model", model)])


def candidates(task: str) -> dict:
    specs = json.load(open(f"{RUN}/specs.json"))
    return {k: CLASSES[v["cls"]](**v["params"]) for k, v in specs.items() if v["cls"] in CLASSES}


def model_selection(s: State) -> dict:
    if os.path.exists(f"{RUN}/rap.json"):
        os.remove(f"{RUN}/rap.json")
    Xtr, _, ytr, _, cv, score = split(s)
    kind = "classification" if s["task"] == "classification" else "regression"
    k, seed = P["cv_folds"], P["random_state_split"]
    cvs = {"StratifiedKFold": f"StratifiedKFold({k},shuffle=True,random_state={seed})",
           "KFold": f"KFold({k},shuffle=True,random_state={seed})", "TimeSeriesSplit": f"TimeSeriesSplit({k})"}
    harness = HARNESS.replace("CV,", cvs[type(cv).__name__] + ",").replace("SCORE", repr(score))
    harness = leak_source() + harness

    def run(code: str) -> dict:
        res = json.loads(sandboxmod.execute(code, {"X": Xtr, "y": ytr.to_frame()}, "scores.json", harness))
        res = {k: v for k, v in res.items() if v["cls"] in CLASSES and np.isfinite(v["score"])}
        if len(res) < 2:
            raise ValueError("need at least 2 working models")
        return res

    wider = {"classification": "from sklearn.linear_model import LogisticRegression\nfrom sklearn.tree import DecisionTreeClassifier\n"
                               "models={'StrongRegLogistic':LogisticRegression(C=0.01,max_iter=2000),'ShallowTree':DecisionTreeClassifier(max_depth=2,random_state=%d)}" % SEED,
             "regression": "from sklearn.linear_model import Ridge\nfrom sklearn.tree import DecisionTreeRegressor\n"
                           "models={'StrongRegRidge':Ridge(alpha=100),'ShallowTree':DecisionTreeRegressor(max_depth=2,random_state=%d)}" % SEED}[kind]
    res, code = llmmod.write_code(
        f"Reviewer feedback: {s.get('feedback', '')}. Define a dict `models` of 4 unfitted {kind} estimators (scikit-learn and XGBoost) with their imports. "
        f"Do not load data or fit. Allowed classes: {list(CLASSES)}. Data: {len(Xtr)} rows, columns {list(Xtr.columns)}.",
        DEFAULT_MODELS[kind], run)
    if "model_selection" in s.get("routed", []):
        res.update(run(wider))   # a rerun must try something new
    json.dump(res, open(f"{RUN}/specs.json", "w"))
    open(f"{RUN}/training.py", "w").write(code)
    scores = {k: v["score"] for k, v in res.items()}
    best = max(scores, key=scores.get)
    return {"scores": scores, "best": best, "log": say(s, "model_selection", f"{ {k: round(v, 4) for k, v in scores.items()} } -> {best}")}


def tuning(s: State) -> dict:
    Xtr, _, ytr, _, cv, score = split(s)
    base = candidates(s["task"])[s["best"]]
    kind = type(base).__name__

    def space(t: optuna.Trial) -> dict:
        if kind == "LogisticRegression":
            return {"C": t.suggest_float("C", 1e-3, 100, log=True)}
        if kind == "Ridge":
            return {"alpha": t.suggest_float("alpha", 1e-3, 100, log=True)}
        p = {"max_depth": t.suggest_int("max_depth", 2, 8)}
        if not kind.startswith("DecisionTree"):
            p["n_estimators"] = t.suggest_int("n_estimators", 50, 200, step=50)
        return p

    def objective(t: optuna.Trial) -> float:
        return cross_val_score(pipe(candidates(s["task"])[s["best"]].set_params(**space(t))), Xtr, ytr, cv=cv, scoring=score).mean()

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=P["tpe_seed"]))
    st.optimize(objective, n_trials=P["n_trials"])
    params = st.best_params if st.trials and st.best_value > s["scores"][s["best"]] else {}
    return {"params": params, "log": say(s, "tuning", str(params or "kept defaults"))}


def evaluation(s: State) -> dict:
    """Validation: out-of-fold predictions on development data. The test set is not touched."""
    X, _, y, _, cv, score = split(s)
    base = pipe(candidates(s["task"])[s["best"]].set_params(**s["params"]))
    truth, pred, proba, hard, thresholds = [], [], [], [], []
    for tr, va in cv.split(X, y):
        m = clone(base).fit(X.iloc[tr], y.iloc[tr])
        truth += list(y.iloc[va])
        if s["task"] == "classification" and y.nunique() == 2:
            inner = cross_val_predict(base, X.iloc[tr], y.iloc[tr], cv=StratifiedKFold(4, shuffle=True, random_state=P["random_state_review_shuffle"]),
                                      method="predict_proba")[:, 1]
            th = max(threshold_grid(), key=lambda t: M.f1_score(y.iloc[tr], inner >= t))
            thresholds.append(round(float(th), 2))
            p_va = m.predict_proba(X.iloc[va])[:, 1]
            proba += list(p_va)
            hard += list((p_va >= th).astype(int))
        else:
            pred += list(m.predict(X.iloc[va]))
    if proba:
        p = np.array(proba)
        pred = np.array(hard)
    if s["task"] == "classification":
        res = {"accuracy": M.accuracy_score(truth, pred), "f1": M.f1_score(truth, pred, average="binary" if proba else "macro")}
        if proba:
            res.update(precision=M.precision_score(truth, pred), recall=M.recall_score(truth, pred), roc_auc=M.roc_auc_score(truth, p))
    else:
        res = {"r2": M.r2_score(truth, pred), "rmse": M.root_mean_squared_error(truth, pred), "mae": M.mean_absolute_error(truth, pred)}
    imp = permutation_importance(m, X.iloc[va], y.iloc[va], n_repeats=3, random_state=SEED, scoring=score)
    json.dump({k: round(float(v), 4) for k, v in pd.Series(imp.importances_mean, index=X.columns).nlargest(8).items()},
              open(f"{RUN}/importance.json", "w"))
    res = {k: round(float(v), 4) for k, v in res.items()}
    return {"validation": res, "log": say(s, "evaluation", f"validation (development data only, thresholds per fold {thresholds}): {res}")}


def report_notes(s: State, yte: np.ndarray, pred: np.ndarray, proba: Any, res: dict) -> None:
    """Added to warnings after the test set is scored. Never used for any decision."""
    notes = json.load(open(f"{RUN}/warnings.json"))
    if s["task"] == "classification":
        counts = load("feat")[s["target"]].value_counts().to_dict()
        notes.append(f"Class counts: {counts}. Test confusion matrix (rows actual, columns predicted): {M.confusion_matrix(yte, pred).tolist()}.")
        if proba is not None and proba.shape[1] == 2:
            pos = int(np.sum(np.asarray(yte) == 1)); hit = int(np.sum((np.asarray(yte) == 1) & (pred == 1)))
            notes.append(f"Recall is {hit} of {pos} positive test cases. Average precision (area under the precision-recall curve): {M.average_precision_score(yte, proba[:, 1]):.3f}.")
    if max(res.get("accuracy", 0), res.get("r2", 0)) >= .999:
        notes.append("Perfect test score: check whether the target is a direct function of a feature. The correlation filter can miss this, especially with several classes.")
    json.dump(notes, open(f"{RUN}/warnings.json", "w"))


def final_test(s: State) -> dict:
    Xtr, Xte, ytr, yte, cv, score = split(s)
    model = pipe(candidates(s["task"])[s["best"]].set_params(**s["params"]))
    if s["task"] == "classification" and ytr.nunique() == 2:
        oof = cross_val_predict(model, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]   # threshold from train only
        th = max(threshold_grid(), key=lambda t: M.f1_score(ytr, oof >= t))
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
        pred = (p >= th).astype(int)
        res = {"accuracy": M.accuracy_score(yte, pred), "precision": M.precision_score(yte, pred), "recall": M.recall_score(yte, pred),
               "f1": M.f1_score(yte, pred), "roc_auc": M.roc_auc_score(yte, p), "threshold": th,
               "baseline_accuracy": max(yte.mean(), 1 - yte.mean())}
    else:
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        res = ({"accuracy": M.accuracy_score(yte, pred), "f1": M.f1_score(yte, pred, average="macro")} if s["task"] == "classification" else
               {"r2": M.r2_score(yte, pred), "rmse": M.root_mean_squared_error(yte, pred), "mae": M.mean_absolute_error(yte, pred)})
    res = {k: round(float(v), 4) for k, v in res.items()}
    joblib.dump(model, f"{RUN}/model.pkl")
    Xtr.to_pickle(f"{RUN}/reference.pkl")
    labels = [str(v) for v in sorted(load("feat")[s["target"]].unique())] if s["task"] == "classification" else None
    report_notes(s, yte, pred, model.predict_proba(Xte) if labels else None, res)
    diagnose(model, Xte, yte, pred, model.predict_proba(Xte) if labels else None, s["task"], labels, score)
    if s["task"] != "timeseries":
        kinds = {c: "number" if pd.api.types.is_numeric_dtype(Xtr[c]) else "text" for c in Xtr}
        joblib.dump({"model": model, "labels": labels, "dtypes": kinds, "threshold": res.get("threshold", .5),
                     "categories": {c: sorted(map(str, Xtr[c].dropna().unique())) for c, k in kinds.items() if k == "text"}},
                    f"{RUN}/bundle.pkl")
    return {"metrics": res, "log": say(s, "final_test", "untouched test set: " + str(res))}


def importances() -> dict:
    """Permutation importance on the holdout (association, not cause)."""
    return json.load(open(f"{RUN}/importance.json"))


# --------------------------------------------------------------------------
# stage-1 upgrades: tracking, data quality, diagnostics, prediction
# --------------------------------------------------------------------------
def track(f):
    """Record the real start, end and status of every graph node."""
    import functools

    @functools.wraps(f)
    def node(s):
        step = {"node": f.__name__, "status": "running", "start": time.time()}
        STEPS.setdefault(RUN, []).append(step)
        try:
            out = f(s)
            step["status"] = "done"
            return out
        except BaseException as e:  # noqa: BLE001
            step["status"] = "waiting" if "Interrupt" in type(e).__name__ else "failed"
            raise
        finally:
            step["seconds"] = round(time.time() - step.pop("start"), 2)
    return node


def quality(df: pd.DataFrame, target: str | None = None) -> list:
    """Report only: [column, issue, rows, %, recommendation and reason]."""
    out, n = [], max(len(df), 1)

    def add(c, issue, k, advice):
        out.append([c, issue, int(k), round(100 * k / n, 1), advice])

    if df.duplicated().sum():
        add("(all)", "duplicate rows", df.duplicated().sum(), "Remove: repeats can leak into the test set")
    for c in df:
        x = df[c]
        miss = x.isna().sum()
        k = x.nunique()
        if miss:
            add(c, "missing values", miss, "Impute (median / most frequent), fitted on training data only")
        if k <= 1:
            add(c, "constant", n, "Drop: carries no information")
            continue
        top = x.value_counts(normalize=True).iloc[0]
        if top > .98:
            add(c, "near-constant", top * n, "Consider dropping")
        if pd.api.types.is_numeric_dtype(x):
            q1, q3 = x.quantile([.25, .75])
            o = ((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).sum()
            if o:
                add(c, "potential outliers", o, "Inspect; kept, since they may be real")
        else:
            s = x.dropna().astype(str)
            bad = (s != s.str.strip().str.lower()).sum()
            if s.str.strip().str.lower().nunique() < k:
                add(c, "inconsistent labels", bad, "Trim spaces and lower-case")
            if pd.to_numeric(s.str.replace(r"[$,]", "", regex=True), errors="coerce").notna().mean() > .9:
                add(c, "number stored as text", len(s), "Convert to numeric")
            elif k > .9 * n and c != target:
                add(c, "potential ID", k, "Exclude: identifiers do not generalise")
    return out


def normalise(df: pd.DataFrame, dtypes: dict) -> pd.DataFrame:
    """Row-preserving version of the default cleaning, for new data."""
    df = df.copy()
    for c, kind in dtypes.items():
        s = df[c].astype("string").str.strip()
        if kind == "number":
            v = s.str.replace(r"[$,]", "", regex=True)
            mult = v.str[-1:].map({"K": 1e3, "M": 1e6}).fillna(1).astype(float)
            df[c] = pd.to_numeric(v.str.rstrip("KM"), errors="coerce").astype(float) * mult
        else:
            df[c] = s.str.lower().astype(object).where(s.notna(), np.nan)
    return df


def diagnose(model: Any, Xte: pd.DataFrame, yte: np.ndarray, pred: np.ndarray, proba: Any,
             task: str, labels: list | None, score: str) -> None:
    imp = permutation_importance(model, Xte, yte, n_repeats=5, random_state=SEED, scoring=score)
    top = pd.Series(imp.importances_mean, index=Xte.columns).nlargest(8)
    json.dump({k: round(float(v), 4) for k, v in top.items()}, open(f"{RUN}/importance.json", "w"))
    binary = proba is not None and proba.shape[1] == 2
    import matplotlib.pyplot as plt
    n_axes = 3 if binary else (1 if task == "classification" else 2)
    fig, ax = plt.subplots(1, n_axes, figsize=(12, 3.6), squeeze=False)
    ax = ax[0]
    text = ""
    if task == "classification":
        M.ConfusionMatrixDisplay.from_predictions(yte, pred, labels=range(len(labels)), display_labels=labels, ax=ax[0], colorbar=False)
        if binary:
            M.RocCurveDisplay.from_predictions(yte, proba[:, 1], ax=ax[1])
            M.PrecisionRecallDisplay.from_predictions(yte, proba[:, 1], ax=ax[2])
        text = M.classification_report(yte, pred, labels=range(len(labels)), target_names=labels, zero_division=0)
    else:
        ax[0].scatter(yte, pred, s=10)
        ax[0].axline((float(yte.mean()),) * 2, slope=1, color="grey")
        ax[0].set(xlabel="actual", ylabel="predicted")
        ax[1].scatter(pred, yte - pred, s=10)
        ax[1].axhline(0, color="grey")
        ax[1].set(xlabel="predicted", ylabel="residual")
    plt.tight_layout()
    plt.savefig(f"{RUN}/diagnostics.png", dpi=120)
    plt.close()
    open(f"{RUN}/classes.txt", "w").write(text)


def predict_new(folder: str, new: pd.DataFrame):
    """Apply a finished run's bundle to new rows. Returns (out, notes)."""
    b = joblib.load(f"{folder}/bundle.pkl")
    missing = [c for c in b["dtypes"] if c not in new]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    X = normalise(new, b["dtypes"])[list(b["dtypes"])]
    notes = []
    for c, kind in b["dtypes"].items():
        blank = int(new[c].isna().sum())
        if blank:
            notes.append(f"{c}: {blank} blank values were imputed")
        if kind == "number":
            bad = int((X[c].isna() & new[c].notna()).sum())
            if bad:
                notes.append(f"{c}: {bad} unreadable values were imputed")
        else:
            unseen = set(X[c].dropna()) - set(b["categories"][c])
            if unseen:
                notes.append(f"{c}: unseen categories {sorted(unseen)[:5]}")
    out = new.copy()
    if b["labels"]:
        p = b["model"].predict_proba(X)
        idx = (p[:, 1] >= b["threshold"]).astype(int) if p.shape[1] == 2 else p.argmax(1)
        out["prediction"] = [b["labels"][i] for i in idx]
        # binary: show P(positive class) next to the cut-off that decided the label.
        # The cut-off is tuned and is often not 0.5, so "probability of the predicted
        # class" could read 0.30 for a predicted 1 and look wrong.
        if p.shape[1] == 2:
            out["positive_class"] = b["labels"][1]
            out["positive_class_probability"] = p[:, 1].round(4)
            out["decision_threshold"] = round(float(b["threshold"]), 4)
        else:
            out["probability_of_prediction"] = p[np.arange(len(p)), idx].round(4)
    else:
        out["prediction"] = b["model"].predict(X).round(2)
    return out, notes


# --------------------------------------------------------------------------
# narrative + report
# --------------------------------------------------------------------------
def facts(s: State) -> dict:
    return {k: s[k] for k in ("goal", "target", "task", "best", "metrics")} | {"top_features": importances()}


def narrative(s: State) -> dict:
    f = facts(s)
    plain = f"{s['best']} predicts {s['target']}. Holdout metrics: {s['metrics']}. Main drivers: {list(f['top_features'])}."
    text = llmmod.write_text(
        f"Write a 3 to 5 sentence business summary of these results. Use only numbers found here, exactly as written: {f}. "
        f"Reviewer feedback: {s.get('feedback', '')}", plain)
    allowed = {float(x) for x in re.findall(r"\d+\.?\d*", json.dumps(f) + plain)}
    if any(float(x) not in allowed for x in re.findall(r"\d+\.\d+", text)):
        text = plain
    return {"narrative": text, "log": say(s, "narrative", text)}


def business_summary(s: State) -> list:
    """Plain-language conclusion; every number is calculated, none is written by the LLM."""
    m, t = s["metrics"], s["target"]
    from backend.tools import answer_question
    factors = answer_question({"folder": RUN, "target": t, "task": s["task"]}, "main factors")
    found = [x for x in factors.split("\n") if x.strip()]
    if s["task"] == "classification" and "recall" in m:
        quality = [f"Of the real '{t}' cases in the test data, the model found {m['recall']:.0%}.",
                   f"Of the cases it flagged, {m['precision']:.0%} were correct.",
                   f"Overall it was right {m['accuracy']:.0%} of the time"
                   + (f"; always guessing the common answer gives {m['baseline_accuracy']:.0%}." if "baseline_accuracy" in m else ".")]
    elif "r2" in m:
        quality = [f"Predictions of {t} are typically off by about {m['mae']:,.0f}."]
    else:
        quality = [f"The model was right {m['accuracy']:.0%} of the time on test data."]
    return [["What we found", found], ["How far to trust the model", quality],
            ["Recommended next steps", ["Look first at the groups with the highest shares or values above, and check whether support or action there makes sense.",
                                        "Try any action on a small group first and compare it with a similar group that gets no action. These patterns do not prove cause.",
                                        "Re-check the model on new data before relying on it."]]]


def report(s: State) -> dict:
    from src.reporting import build_reports

    business = business_summary(s)
    confusion = None
    if s["task"] == "classification" and "recall" in s["metrics"]:
        _, Xte, _, yte, _, _ = split(s)
        model = joblib.load(f"{RUN}/model.pkl")
        hard = (model.predict_proba(Xte)[:, 1] >= s["metrics"]["threshold"]).astype(int)
        confusion = M.confusion_matrix(yte, hard).tolist()
    build_reports(s | {"confusion": confusion}, {
        "run": RUN, "clean": load("clean"), "feat": load("feat"), "pipeline": CFG["pipeline"], "score": split(s)[-1],
        "importance": importances(), "quality": quality(load("raw"), s["target"]), "business": business,
        "rap": json.load(open(f"{RUN}/rap.json")) if os.path.exists(f"{RUN}/rap.json") else None})
    json.dump(business, open(f"{RUN}/business.json", "w"))
    has = lambda f: os.path.exists(f"{RUN}/{f}")  # noqa: E731
    sr = success_rate(True, has("model.pkl"), has("report.pdf") and has("bundle.pkl"),
                      bool(s.get("checks", {}).get("beats_baseline")))
    score = nps(s["metrics"])
    paper = {"SR": sr, "NPS": round(score, 4), "CS": round(cs(sr, score), 4), "sr_rubric": "project rubric, not the paper's"}
    json.dump(paper, open(f"{RUN}/paper_scores.json", "w"))
    json.dump(sandboxmod.RUNS, open(f"{RUN}/execution.json", "w"))   # counts since server start
    return {"log": say(s, "report", f"saved report.pdf; SR={paper['SR']} NPS={paper['NPS']} CS={paper['CS']} (SR: project rubric)")}


# --------------------------------------------------------------------------
# reviewer (base version; amelioration.py upgrades it)
# --------------------------------------------------------------------------
MAX_REROUTES = P["max_reroutes_base"]


def snapshot(s: State, clean: pd.DataFrame, feat: pd.DataFrame) -> dict:
    return {"data_hash": int(pd.util.hash_pandas_object(clean, index=False).sum()), "rows": len(clean),
            "features": [c for c in feat if c != s["target"]], "models": sorted(s["scores"]), "validation": s["validation"]}


def effect_of(before: dict, after: dict) -> str:
    changes = [f"{k}: {before[k]} -> {after[k]}" for k in ("data_hash", "rows", "features", "models", "validation") if before[k] != after[k]]
    return "; ".join(changes) or "NO EFFECT: the requested revision changed nothing"


def find_problem(s: State, clean: pd.DataFrame, feat: pd.DataFrame):
    """Return (stage, reason) for the first fixable problem not yet retried, else (None, '')."""
    t, done = s["target"], s.get("routed", [])
    ids = [c for c in feat if c != t and not pd.api.types.is_numeric_dtype(feat[c]) and feat[c].nunique() > .9 * len(feat)]
    cv = max(s["scores"].values())
    if len(done) >= MAX_REROUTES:
        return None, ""
    constant = [c for c in clean if c != t and clean[c].nunique() <= 1]
    checks = [("cleaning", clean.duplicated().sum() > 0 or bool(constant), f"duplicates or constant columns survived cleaning {constant}"),
              ("features", bool(ids), f"identifier columns reached the model: {ids}"),
              ("model_selection", (s["task"] == "classification" and s["validation"].get("roc_auc") is not None and cv < .6)
               or (s["task"] == "regression" and cv < .1), "cross-validation is close to guessing")]
    return next(((stage, why) for stage, bad, why in checks if bad and stage not in done), (None, ""))


def reviewer(s: State) -> dict:
    clean, feat = load("clean"), load("feat")
    v = s["validation"]
    stage, why = find_problem(s, clean, feat)
    extra = {}
    if stage:
        extra["routed"] = s.get("routed", []) + [stage]
        if stage == "features":
            ids = [c for c in feat if c != s["target"] and not pd.api.types.is_numeric_dtype(feat[c]) and feat[c].nunique() > .9 * len(feat)]
            extra["exclude"] = s.get("exclude", []) + ids
    else:
        why = "no new fixable problem; proceed to the final test"
    notes = []
    if len(feat) < 200:
        notes.append(f"Small dataset ({len(feat)} rows): estimates are unstable.")
    if s["task"] == "classification" and feat[s["target"]].value_counts(normalize=True).min() < .2:
        notes.append("Imbalanced classes: judge recall and precision, not accuracy.")
    weak = v.get("roc_auc", 1) < .65 or v.get("r2", 1) < .2 or len(feat) < 100
    if weak:
        notes.append("Validation evidence is insufficient to rely on this model.")
    verdict = "revise" if stage else "warn" if weak else "approve"
    if s.get("routed"):
        notes.append(f"Stages rerun after review: {s['routed']}. Decisions used validation data only.")
    json.dump(notes, open(f"{RUN}/warnings.json", "w"))
    past = [dict(d) for d in s.get("decisions", [])]
    now = snapshot(s, clean, feat)
    if past:
        past[-1]["effect"] = effect_of(past[-1]["before"], now)
    if any("near-perfect" in d["reason"] for d in past):
        notes.append("A feature was removed for near-perfect scores. Check the recorded effect: it may have been real signal.")
        json.dump(notes, open(f"{RUN}/warnings.json", "w"))
    if max(v.get("roc_auc", 0), v.get("r2", 0)) > .999:
        verdict = "warn" if verdict == "approve" else verdict
        notes.append(f"Near-perfect validation score. Check that '{next(iter(importances()))}' is known before the outcome happens. It was not removed.")
        why += "; near-perfect score flagged for a person to check"
        json.dump(notes, open(f"{RUN}/warnings.json", "w"))
    if past and past[-1]["effect"].startswith("NO EFFECT"):
        notes.append(f"Rerun of {past[-1]['next']} had no effect.")
        json.dump(notes, open(f"{RUN}/warnings.json", "w"))
    before_keys = now
    decision = {"before": before_keys, "effect": "pending" if stage else "none (no rerun)", "round": len(s.get("decisions", [])) + 1,
                "verdict": verdict, "next": stage or "final_test", "reason": why, "validation": v}
    return {**extra, "decisions": past + [decision], "route": stage or "final_test", "review": verdict,
            "feedback": why, "log": say(s, "reviewer", f"{verdict} -> {stage or 'final_test'}: {why}")}


# --------------------------------------------------------------------------
# the LangGraph
# --------------------------------------------------------------------------
def planning(s: State) -> dict:
    from src.planning import planning as run_planning
    return run_planning(s)


chain = [cleaning, eda, features, model_selection, planning, tuning, evaluation, reviewer, final_test, narrative, report]

_graph = None


def build_graph():
    """Compile the StateGraph with the (possibly upgraded) agent functions."""
    global _graph
    g = StateGraph(State)
    for f in [supervisor, escalate, *chain]:
        g.add_node(f.__name__, track(f))
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: "cleaning" if s["confidence"] >= .6 else "escalate", ["cleaning", "escalate"])
    g.add_edge("escalate", "cleaning")
    for a, b in zip(chain, chain[1:]):
        if a is not reviewer:
            g.add_edge(a.__name__, b.__name__)
    g.add_conditional_edges("reviewer", lambda s: s["route"], ["cleaning", "features", "model_selection", "evaluation", "final_test"])
    g.add_edge("report", END)
    _graph = g.compile(checkpointer=MemorySaver())
    return _graph


def pipeline_run(path: str, goal: str, target: str = ""):
    """Yield (log text, final state or None) while the graph runs."""
    if _graph is None:
        build_graph()
    cfg = {"configurable": {"thread_id": os.urandom(6).hex()}}
    state = {}
    log = []
    for step in _graph.stream({"path": path, "goal": goal, "target": target.strip()}, cfg, stream_mode="updates"):
        # langgraph >= 1.x yields (node_name, update) tuples; older versions yield {node: update}.
        for node, upd in step.items() if isinstance(step, dict) else [step]:
            if node == "__interrupt__":
                yield "\n".join(log) + "\nPlease type the target column and run again.", None
                return
            state.update(upd)
            log = upd.get("log", log)
        yield "\n".join(log), None
    yield "\n".join(log), {**state, "goal": goal}
