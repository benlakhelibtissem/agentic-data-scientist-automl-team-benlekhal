"""Ask-Your-Data tool system (the improved, validated answer path) plus the
keyword-based ``answer_question`` baseline used by the benchmark.

Design (amelioration): Python computes every number. The LLM (Groq/Qwen) may
only *choose* a tool and columns; its choice is validated against the data
(column names must exist, arity must fit the tool), and a rule engine remains
the deterministic fallback.
"""
from __future__ import annotations

import difflib
import os
import re

import numpy as np
import pandas as pd

from backend import llm as llmmod
from src import model as modelmod  # noqa: F401 — keeps RUN/target helpers available for callers


def folder_of(r: dict) -> str:
    return r.get("folder") or "runs/" + r["id"]


def table(d: dict, fmt: str = "{:g}") -> str:
    return "\n".join(f"  {k}: {fmt.format(v)}" for k, v in d.items())


# --------------------------------------------------------------------------
# registered tools
# --------------------------------------------------------------------------
def t_summary(df, raw, r, cols):
    return (f"Original: {len(raw)} rows, {raw.shape[1]} columns, {raw.duplicated().sum()} duplicate rows. "
            f"Cleaned: {len(df)} rows.\n" + "\n".join(f"  {c}: {df[c].dtype}" for c in df)), None


def t_missing(df, raw, r, cols):
    m = raw[cols or list(raw)].isna().sum().sort_values(ascending=False)
    m = m if cols else m[m > 0]
    return ("Missing values in the original data:\n" + table(m.to_dict()) if len(m) else "No missing values."), m.to_dict()


def t_counts(df, raw, r, cols):
    d = df[cols[0]].value_counts().head(5).to_dict()
    return f"Most frequent values of {cols[0]}:\n" + table(d), d


def t_distribution(df, raw, r, cols):
    x = df[cols[0]]
    if not pd.api.types.is_numeric_dtype(x) or x.nunique() <= 6:
        return t_counts(df, raw, r, cols)
    h, e = np.histogram(x.dropna(), bins=8)
    d = {f"{a:g} to {b:g}": int(n) for n, a, b in zip(h, e, e[1:])}
    return f"{cols[0]}: mean {x.mean():.2f}, median {x.median():.2f}, range {x.min():g} to {x.max():g}.\n" + table(d), d


def t_group(df, raw, r, cols):
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in cols if c not in num]
    if len(cols) == 1:  # "compare average values by <column>": every numeric column per group
        col = cols[0]
        key = df[col]
        if pd.api.types.is_numeric_dtype(key) and key.nunique() > 10:
            key = pd.qcut(key, 4, duplicates="drop")
        others = [c for c in df.select_dtypes("number") if c != col and not c.lower().endswith("_id")]
        if not others:
            raise ValueError("There are no numeric columns to compare.")
        means = df.groupby(key, observed=True)[others].mean().T.round(2)
        means.columns = [f"{col}={v}" for v in means.columns]
        return f"Average of each numeric column by {col} (association, not cause):\n" + means.to_string(), None
    if not num or not cat:
        raise ValueError("Name one numeric column and one category column.")
    d = df.groupby(cat[0])[num[0]].mean().sort_values(ascending=False).round(2).to_dict()
    return f"Average {num[0]} by {cat[0]}:\n" + table(d), d


def t_correlation(df, raw, r, cols):
    t = r["target"]
    y = df[t] if pd.api.types.is_numeric_dtype(df[t]) else pd.Series(pd.factorize(df[t], sort=True)[0], index=df.index)
    if cols:
        a, b = cols[0], cols[1] if len(cols) > 1 else t
        pair = {}
        for c in (a, b):
            x = df[c]
            if not pd.api.types.is_numeric_dtype(x):
                if x.nunique() != 2:
                    raise ValueError(f"{c} is not a number or a yes/no column, so a correlation is not meaningful. "
                                     f"Try: compare average values by {c}.")
                x = pd.Series(pd.factorize(x, sort=True)[0], index=df.index).where(x.notna())
            pair[c] = x.astype(float)
        v = pair[a].corr(pair[b])
        if pd.isna(v):
            raise ValueError(f"The correlation of {a} and {b} cannot be calculated (no variation).")
        size = abs(v)
        strength = "almost no" if size < .1 else "a weak" if size < .3 else "a moderate" if size < .5 else "a strong"
        sign = "" if size < .1 else " positive" if v > 0 else " negative"
        return (f"There is {strength}{sign} linear link between {a} and {b} (r = {v:.3f}). "
                "This is association, not cause."), None
    num = [c for c in df.select_dtypes("number") if c != t]
    if not num:
        raise ValueError("There are no numeric columns to correlate.")
    d = df[num].corrwith(y).dropna()
    d = d[d.abs().sort_values(ascending=False).index].round(3).to_dict()
    return f"Correlation of numeric columns with {t} (association, not cause):\n" + table(d), d


def t_outliers(df, raw, r, cols):
    d = {}
    for c in cols or df.select_dtypes("number"):
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        q1, q3 = df[c].quantile([.25, .75])
        w = 1.5 * (q3 - q1)
        d[c] = int(((df[c] < q1 - w) | (df[c] > q3 + w)).sum())
    return "Values outside 1.5 x the interquartile range:\n" + table(d), d


def t_top(df, raw, r, cols):
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    if not num:
        raise ValueError("Name a numeric column to sort by.")
    return f"Five rows with the highest {num[0]}:\n" + df.nlargest(5, num[0]).to_string(index=False), None


def t_compare(df, raw, r, cols):
    q = "factors " + " ".join(cols)
    return answer_question(r, q if cols else "main factors"), None


def t_model(df, raw, r, cols):
    return answer_question(r, "why was this model selected"), None


def t_importance(df, raw, r, cols):
    d = r["importance"]
    return "Permutation importance on the test set (size of contribution, not direction):\n" + table(d), d


def t_unsupported(df, raw, r, cols):
    return "I can't answer that from this dataset. Try asking about: " + ", ".join(df.columns) + ".", None


TOOLS = {
    "summary": (t_summary, 0, "dataset size, types"),
    "missing": (t_missing, 0, "missing values"),
    "value_counts": (t_counts, 1, "most frequent categories"),
    "distribution": (t_distribution, 1, "distribution or average of a column"),
    "group_mean": (t_group, 2, "average of a number per category"),
    "compare_target": (t_compare, 0, "how features relate to the target"),
    "correlation": (t_correlation, 0, "numeric correlation with target"),
    "outliers": (t_outliers, 0, "unusual values"),
    "top_rows": (t_top, 1, "highest rows"),
    "model": (t_model, 0, "model choice, scores, weaknesses"),
    "importance": (t_importance, 0, "feature importance"),
    "unsupported": (t_unsupported, 0, "cannot be answered from the data"),
}

RULES = [
    ("unsupported", r"\b(why (did|does|is|will) (this|that|a|one) (customer|row|person)|cause[sd]? of|weather|forecast next|stock price|who is|capital of|why did (they|he|she))\b"),
    ("missing", r"missing|null|blank|empty|not filled|absent|gaps"),
    ("outliers", r"outlier|unusual|anomal|extreme|weird|strange|odd values"),
    ("importance", r"importan|contribut|drive[sn]? the model|model rely"),
    ("model", r"\bmodel\b|accura|recall|precision|roc|weakness|reliab"),
    ("correlation", r"^(?!.*\b(factor|associat|driv|caus)).*(correlat|linear (link|relationship))"),
    ("compare_target", r"factor|associat|differ|\brelat|affect|influence|tend to|more likely|pattern"),
    ("correlation", r"correlat"),
    ("top_rows", r"highest (rows|records|customers)|top \d+ (rows|records|customers)|largest"),
    ("group_mean", r"(average|mean|compare).*\b(by|per|between|across|for each)\b"),
    ("value_counts", r"frequen|common|count|how many .* each|categor"),
    ("distribution", r"distribut|average|mean|median|histogram|range|typical|spread|usual"),
    ("summary", r"summar|overview|how (many|big)|rows|columns|shape|data ?types|duplicate"),
]


def ambiguous_words(q: str, columns: list[str]) -> dict:
    """A word shared by several column names, with no column named in full."""
    low = q.lower().replace("_", " ")
    if any(c.lower().replace("_", " ") in low for c in columns if len(c) > 2):
        return {}
    hits = {w: [c for c in columns if w in [t.rstrip("s") for t in c.lower().split("_")]]
            for w in {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", low)}}
    return {w: v for w, v in hits.items() if len(v) > 1}


def fix_typos(q: str, columns: list[str]) -> str:
    vocab = {t for c in columns for t in c.lower().split("_") if len(t) > 3}

    def fix(m: re.Match) -> str:
        w = m.group(0)
        near = difflib.get_close_matches(w, vocab, 1, .84) if len(w) > 3 and w not in vocab else []
        return near[0] if near else w

    return re.sub(r"[a-z]+", fix, q.lower())


def find_columns(q: str, columns: list[str]) -> list[str]:
    low = re.sub(r"\bsupport(s|ed)? (your|the|this|these|my)\b", "", q.lower().replace("_", " "))
    words = {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", low)}
    score = {c: len({t.rstrip("s") for t in c.lower().split("_") if len(t) > 2} & words) for c in columns}

    def named(c: str) -> bool:   # whole words only; 1-2 letter names need "of/by/about/column X"
        n = re.escape(c.lower().replace("_", " "))
        return bool(re.search(rf"\b(column|of|by|about) {n}\b" if len(c) < 3 else rf"(?<![a-z0-9]){n}s?(?![a-z0-9])", low))

    full = [c for c in columns if named(c)]
    used = {t.rstrip("s") for c in full for t in c.lower().split("_")}
    return full + [c for c in columns if c not in full and not ({t.rstrip("s") for t in c.lower().split("_") if len(t) > 2} & words) <= used and score[c] and c.lower() != "customer_id"]


def valid_args(tool: str, cols: list, df: pd.DataFrame) -> bool:
    """True when the columns suit the tool."""
    if not isinstance(cols, list) or not all(isinstance(c, str) and c in df for c in cols):
        return False
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    if tool == "group_mean":
        return len(num) >= 1 and len(cols) > len(num)
    if tool == "top_rows":
        return len(num) >= 1
    return len(cols) >= TOOLS[tool][1]


PAIR = re.compile(r"correlat\w*\s+(?:is there\s+)?between\s+(.+?)\s+and\s+(.+?)\s*(?:[?.!,(]|$)")
GENERIC = {"the", "a", "an", "all", "any", "numeric", "other", "each", "features", "feature", "columns", "column",
           "variables", "variable", "target", "it", "them", "data"}


def direct_request(low: str, df: pd.DataFrame) -> dict | None:
    """Question shapes that must not depend on the keyword rules or on Qwen."""
    m = PAIR.search(low)
    if m:
        terms = [" ".join(w for w in re.findall(r"[a-z0-9_]+", g) if w not in GENERIC) for g in m.groups()]
        if all(terms):
            found = [find_columns(term, list(df)) for term in terms]
            missing = [term for term, f in zip(terms, found) if not f]
            if missing:
                names = " or ".join(f"'{x.replace('_', ' ')}'" for x in missing)
                return {"tool": "unsupported", "columns": [], "method": "column not found",
                        "clarify": f"This dataset has no column matching {names}. Columns: {', '.join(df.columns)}."}
            if all(len(f) == 1 for f in found):
                return {"tool": "correlation", "columns": [found[0][0], found[1][0]], "method": "two named columns"}
    m = re.search(r"\bcompare\s+(?:the\s+)?(?:average|mean)\s+(?:values?|features?|columns?|everything)\s+(?:by|per|across)\s+(.+)", low)
    if m:
        cols = find_columns(m.group(1), list(df))
        if len(cols) == 1:
            return {"tool": "group_mean", "columns": cols, "method": "all numeric columns by one column"}
    return None


def plan(q: str, df: pd.DataFrame, previous: dict | None = None) -> dict:
    low = fix_typos(q, list(df))
    direct = direct_request(low, df)
    if direct:
        return direct
    cols = find_columns(low, list(df))
    unclear = ambiguous_words(low, list(df))
    if unclear:
        return {"tool": "unsupported", "columns": [], "method": "ambiguous",
                "clarify": f"Which column do you mean: {sorted({c for v in unclear.values() for c in v})}?"}
    if re.search(r"\b(should (i|we)|tomorrow|next (week|month|year))\b", low):
        return {"tool": "unsupported", "columns": [], "method": "asks for advice or a forecast, which the data tools cannot give"}
    hit = next(((name, m.group(0)) for name, pattern in RULES if (m := re.search(pattern, low))), None)
    tool, method = (hit[0], f"keyword '{hit[1]}'") if hit else ("unsupported", "no rule matched")
    follow = previous and re.match(r"\s*(and\b|what about|how about|same for)", low)
    if follow and (not hit or tool == "distribution" and previous["tool"] != "distribution"):
        tool, method = previous["tool"], "follow-up of the previous question"
        kind = lambda c: pd.api.types.is_numeric_dtype(df[c])  # noqa: E731
        cols = cols + [c for c in previous["columns"] if c in df and tool == "group_mean" and not any(kind(c) == kind(n) for n in cols)]
    note = ""
    if llmmod.is_configured():
        got = llmmod.llm(f"Question: {q}\nColumns: {list(df)}\nPrevious tool call: {previous}\nTools: "
                         f"{ {k: v[2] for k, v in TOOLS.items()} }\nUse 'unsupported' if the data cannot answer. Keys: tool, columns (list).",
                         {"tool": "", "columns": []})
        picked = []
        if got["tool"] in TOOLS and len(got["columns"]) <= 3 and all(isinstance(c, str) for c in got["columns"]) and len(set(got["columns"])) == len(got["columns"]):
            # columns named in the question win over Qwen's; Qwen may add to them but never drop or swap them
            picked = cols if cols and valid_args(got["tool"], cols, df) else got["columns"] or cols
        if picked and not set(cols) <= set(picked):
            picked = []
        if got["tool"] == "unsupported" and tool != "unsupported" and valid_args(tool, cols, df):
            note = "Qwen said unsupported; the rules can answer. "
        elif got["tool"] in TOOLS and valid_args(got["tool"], picked, df):
            tool, cols, method = got["tool"], picked, "Qwen's choice"
        elif got["tool"]:
            note = "Qwen's choice failed validation. "
    if not valid_args(tool, cols, df):
        note += f"'{tool}' needs columns that the question does not name. "
        tool = "unsupported"
    return {"tool": tool, "columns": cols, "method": note + method}


def ask_data(r: dict, q: str, previous: dict | None = None) -> dict:
    df = pd.read_pickle(f"{folder_of(r)}/clean.pkl")
    raw = pd.read_pickle(f"{folder_of(r)}/raw.pkl")
    p = plan(q, df, previous)
    fn, needs, _ = TOOLS[p["tool"]]
    use = [c for c in p["columns"]
           if c != r["target"] or p["tool"] in ("distribution", "value_counts", "missing", "group_mean")]
    if p["tool"] == "correlation" and len(p["columns"]) == 2:
        use = p["columns"]
    needs = 1 if p["method"] == "all numeric columns by one column" else needs
    try:
        if len(use) < needs:
            raise ValueError(f"Please name {needs} column(s): {', '.join(df.columns)}.")
        text, data = (p["clarify"], None) if p.get("clarify") else fn(df, raw, r, use)
    except Exception as e:  # noqa: BLE001
        text, data = f"I could not run that: {e}", None
    chart = [[str(k), abs(float(v))] for k, v in data.items()] if data else None
    return {**p, "columns": use, "text": text, "chart": chart}


# --------------------------------------------------------------------------
# AI Data Scientist additions (read the run's workflow state and artifacts)
# --------------------------------------------------------------------------
def t_workflow(df, raw, r, cols):
    steps = [f"  {s['node']}: {s['status']} ({s.get('seconds', '?')} s)" for s in r.get("steps", [])]
    review = [f"  Round {d['round']}: {d['verdict']} -> {d['next']}. {d['reason']}. Effect: {d['effect'][:160]}" for d in r.get("decisions", [])]
    return "Workflow of this run:\n" + "\n".join(steps) + "\nReviewer decisions:\n" + "\n".join(review or ["  none recorded"]), None


def t_predictions(df, raw, r, cols):
    path = f"{folder_of(r)}/predictions.csv"
    if not os.path.exists(path):
        return "No predictions have been made for this run yet. Use the Predict tab of the run first.", None
    p = pd.read_csv(path)
    counts = p["prediction"].value_counts().head(8).to_dict()
    return f"Latest prediction batch: {len(p)} rows.\n{table(counts)}\nFirst rows:\n{p.head(5).to_string(index=False)}", counts


def t_evaluation(df, raw, r, cols):
    lines = ["Final test (untouched data): " + ", ".join(f"{k} {v}" for k, v in r["metrics"].items()),
             "Validation (development data): " + ", ".join(f"{k} {v}" for k, v in r.get("validation", {}).items())]
    path = f"{folder_of(r)}/classes.txt"
    if os.path.exists(path) and open(path).read().strip():
        lines.append(open(path).read())
    return "\n".join(lines + r.get("warnings", [])), None


TOOLS.update({
    "workflow": (t_workflow, 0, "workflow stages, timings, reviewer decisions"),
    "predictions": (t_predictions, 0, "predictions already made with the trained model"),
    "evaluation": (t_evaluation, 0, "confusion matrix, ROC, precision-recall, residuals"),
})
_at = next(i for i, (name, _) in enumerate(RULES) if name == "model")
RULES[_at:_at] = [("evaluation", r"confusion|roc curve|precision.recall|residual|diagnostic|actual (vs|versus)"),
                  ("workflow", r"workflow|\bstages?\b|\bsteps?\b|agent|reviewer|rerun|how long"),
                  ("predictions", r"\bpredictions\b|predicted rows|scored")]


def lead(tool: str, data: dict | None) -> str:
    """One plain sentence built only from the computed result."""
    if not data:
        return ""
    name, value = max(data.items(), key=lambda kv: abs(float(kv[1])))
    return {"missing": f"{name} has the most missing values ({value:g}).",
            "value_counts": f"The most common value is {name} ({value:g} rows).",
            "group_mean": f"{name} has the highest average ({value:g}).",
            "correlation": f"{name} has the strongest linear link with the target (r = {value:g}).",
            "outliers": f"{name} has the most unusual values ({value:g}).",
            "importance": f"The model relies most on {name}.",
            "predictions": f"The most frequent prediction is {name} ({value:g} rows)."}.get(tool, "")


def model_lead(r: dict, q: str) -> str:
    """Answer "why this model" and "how accurate" differently, from the stored results."""
    low, m = q.lower(), r.get("metrics", {})
    if re.search(r"why|select|chose|choos", low) and r.get("best") in r.get("scores", {}):
        return (f"{r['best']} was selected because it scored best in cross-validation "
                f"({r['metric']} {r['scores'][r['best']]:.3f}) among the {len(r['scores'])} models tried.")
    if "accura" in low and "accuracy" in m and "baseline_accuracy" in m:
        acc, base = m["accuracy"], m["baseline_accuracy"]
        verdict = ("higher than" if acc > base else "LOWER than" if acc < base else "the same as")
        return (f"Accuracy on the holdout data is {acc:.1%}, which is {verdict} "
                f"always guessing the most common class ({base:.1%}).")
    return ""


_ask_core = ask_data


def ask_data(r: dict, q: str, previous: dict | None = None) -> dict:
    """Ameliorated ask: lead sentence + optional diagnostic image attached."""
    out = _ask_core(r, q, previous)
    first = lead(out["tool"], dict(out["chart"] or []) if out["tool"] != "correlation" else None)
    if out["tool"] == "correlation" and out["chart"]:
        first = f"{out['chart'][0][0]} has the strongest linear link with the target (size {out['chart'][0][1]:g})."
    if out["tool"] == "model":
        first = model_lead(r, q)
    if first:
        out["text"] = first + "\n\n" + out["text"]
    out["image"] = "diagnostics.png" if out["tool"] == "evaluation" else None
    return out


# --------------------------------------------------------------------------
# keyword baseline (the "original paper" answer path, for the benchmark)
# --------------------------------------------------------------------------
def answer_question(r: dict, q: str) -> str:
    """All numbers and directions come from pandas. The LLM may only choose a column."""
    df = pd.read_pickle(f"{r.get('folder') or 'runs/' + r['id']}/clean.pkl")
    t = r["target"]
    low = q.lower().replace("_", " ")
    low = re.sub(r"\bsupport(s|ed)? (your|the|this|these|each|my|our)\b", "", low)   # the verb, not the support_calls column
    cols = [c for c in df.columns if c != t and not (c.lower().endswith("id") and df[c].nunique() > .9 * len(df))]

    def has(*words):
        return any(re.search(rf"\b{w}", low) for w in words)

    score = {c: sum(has(re.escape(w.rstrip("s")) + r"s?\b") for w in c.lower().split("_") if len(w) > 3) for c in cols}
    hit = [c for c in cols if score[c] and score[c] == max(score.values())]
    if has("why .*(model|chosen|select)", "weak", "limitation", "how (good|accurate)", "accuracy", "recall", "precision"):
        lines = [f"{r['best']} had the best cross-validation {r['metric']}: " + ", ".join(f"{k} {v:.3f}" for k, v in r["scores"].items()),
                 "Holdout results: " + ", ".join(f"{k} {v}" for k, v in r["metrics"].items())]
        return "\n".join(lines + (r.get("warnings") or []) + ["These come from a single holdout split, so treat them as estimates."])
    broad = has("pattern", "factor", "associat", "influence", "drive", "important", "affect")
    if has("correlat") and not broad:   # "correlation vs causation" in a factor question is not a matrix request
        num = df[cols].select_dtypes("number").corr()
        pairs = [(a, b, num.loc[a, b]) for i, a in enumerate(num) for b in num.columns[i + 1:]]
        if not pairs:
            return "There are fewer than two numeric feature columns to correlate."
        return "Correlations (-1 to 1):\n" + "\n".join(f"{a} and {b}: {v:.2f}" for a, b, v in sorted(pairs, key=lambda p: -abs(p[2]))[:6])
    if not hit and not broad:
        pick = llmmod.llm(f"Question: {q}\nColumns: {cols}. Which one column is it about? Use an empty string if none. Key: column.", {"column": ""})["column"]
        hit = [pick] if pick in cols else []
    if hit and has("average", "mean", "median", "distribution", "minimum", "maximum"):
        out = []
        for c in hit:
            x = df[c]
            if pd.api.types.is_numeric_dtype(x):
                out.append(f"{c}: mean {x.mean():.2f}, median {x.median():.2f}, range {x.min():g} to {x.max():g} ({x.count()} values, {x.isna().sum()} missing)")
            else:
                out.append(f"{c}: " + ", ".join(f"{k} {v}" for k, v in x.value_counts().head(10).items()))
        return "\n".join(out)
    if not hit and not broad:
        return "I can't answer that from this dataset. Ask about these columns: " + ", ".join(cols) + ". You can also ask about patterns, correlations or the model."
    if r["task"] == "classification":
        labels = sorted(df[t].astype(str).unique())
        pos = "yes" if "yes" in labels else labels[-1]
        y = (df[t].astype(str) == pos).astype(float)
        what = f"share with {t} = {pos}"
        fmt = lambda v: f"{v:.0%}"  # noqa: E731
    else:
        y = df[t].astype(float)
        what = f"average {t}"
        fmt = lambda v: f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}"  # noqa: E731
    found = []
    for c in hit or cols:
        x = df[c]
        if pd.api.types.is_numeric_dtype(x) and x.nunique() > 6:
            x = pd.qcut(x, 4, duplicates="drop")
        if isinstance(x.dtype, pd.CategoricalDtype) and pd.api.types.is_numeric_dtype(df[c]):
            ends = df[c].groupby(x, observed=False).agg(["min", "max"])
            x = x.cat.rename_categories([f"{a:g}" if a == b else f"{a:g} to {b:g}" for a, b in ends.values])
        g = y.groupby(x, observed=True).agg(["mean", "size"])
        big = g[g["size"] >= 20]
        if len(big) > 1:
            found.append((float((big["mean"].max() - big["mean"].min()) / (1 if r["task"] == "classification" else y.std())), c, g))
    if not found:
        return "There are too few rows per group to compare reliably."
    found.sort(key=lambda f: -f[0])
    out = [f"Overall {what}: {fmt(y.mean())}."]
    for gap, c, g in found[:3]:
        out.append(f"\n{c} ({'little' if gap < .1 else 'clear'} difference between groups):")
        out += [f"  {k}: {fmt(v['mean'])} ({int(v['size'])} rows{', too few to trust' if v['size'] < 20 else ''})" for k, v in g.head(10).iterrows()]
    out.append("\nThese are associations in this dataset, not proof of cause.")
    return "\n".join(out)
