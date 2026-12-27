"""PDF layout for the technical and business reports.

Every sentence here is built from computed values; no report text comes from the LLM.
"""
from __future__ import annotations

import os
import textwrap
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table)

WIDTH = 17 * cm
NAMES = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC AUC",
         "r2": "R²", "rmse": "RMSE", "mae": "MAE"}
SCORES = {"roc_auc": "ROC AUC", "f1_macro": "macro F1", "r2": "R²", "neg_root_mean_squared_error": "negative RMSE"}


class Doc:
    """A small helper that collects the parts of one PDF."""

    def __init__(self, run: str):
        self.run, self.story, self.figures, self.tables = run, [], 0, 0
        self.st = getSampleStyleSheet()
        for k in ("Heading1", "Heading2", "Heading3"):
            self.st[k].keepWithNext = 1
        self.st["BodyText"].leading = 14
        self.st["Code"].fontSize = 7.5
        self.st["Code"].leading = 9
        self.st["Code"].leftIndent = 0

    def p(self, text, style="BodyText"):
        return Paragraph(escape(str(text)), self.st[style])

    def head(self, text, style="Heading2"):
        self.story.append(self.p(text, style))

    def text(self, *lines):
        self.story.extend(self.p(x) for x in lines)

    def bullets(self, lines):
        self.story.extend(Paragraph(escape(str(x)), self.st["BodyText"], bulletText="•") for x in lines)

    def table(self, rows, caption, widths=None):
        self.tables += 1
        n = len(rows[0])
        t = Table([[self.p(c) for c in r] for r in rows], colWidths=widths or [WIDTH / n] * n, repeatRows=1, hAlign="LEFT",
                  style=[("GRID", (0, 0), (-1, -1), .4, colors.lightgrey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8edf7")),
                         ("VALIGN", (0, 0), (-1, -1), "TOP")])
        block = [self.p(f"Table {self.tables}. {caption}", "Italic"), Spacer(1, 3), t, Spacer(1, 8)]
        self.story.extend([KeepTogether(block)] if len(rows) <= 20 else block)

    def figure(self, name, caption, height=8.5 * cm):
        path = f"{self.run}/{name}"
        if not os.path.exists(path):
            return
        self.figures += 1
        im = Image(path)
        r = min(WIDTH / im.imageWidth, height / im.imageHeight)
        im.drawWidth, im.drawHeight = im.imageWidth * r, im.imageHeight * r
        self.story.append(KeepTogether([im, self.p(f"Figure {self.figures}. {caption}", "Italic"), Spacer(1, 8)]))

    def code(self, text):
        lines = []
        for line in text.splitlines():
            lines += textwrap.wrap(line, 100, subsequent_indent="    ", drop_whitespace=False,
                                   replace_whitespace=False) or [""]
        self.story.append(Preformatted("\n".join(lines), self.st["Code"]))

    def build(self, filename):
        def footer(canvas, doc):
            canvas.setFont("Helvetica", 8)
            canvas.drawRightString(19 * cm, 1.1 * cm, f"Page {doc.page}")

        SimpleDocTemplate(f"{self.run}/{filename}", leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm,
                          bottomMargin=1.7 * cm).build(self.story, onFirstPage=footer, onLaterPages=footer)


def read(path):
    with open(path) as f:
        return f.read()


def findings(s: dict, positive: str) -> list:
    """Plain statements about the final test result."""
    m, t = s["metrics"], s["target"]
    if s["task"] == "classification" and "recall" in m:
        out = [f"On unseen test data the model found {m['recall']:.1%} of the cases where {t} = {positive}.",
               f"Of the cases it flagged, {m['precision']:.1%} were correct, so {1 - m['precision']:.1%} were false alarms."]
        base = m.get("baseline_accuracy")
        if base is not None:
            out.append(f"Accuracy is {m['accuracy']:.1%}. Always predicting the most common class gives {base:.1%}"
                       + (f" but never identifies the other class. Accuracy alone is therefore misleading here."
                          if m["accuracy"] <= base else "."))
        if "roc_auc" in m:
            out.append(f"ROC AUC is {m['roc_auc']:.3f} (0.5 is random ranking, 1.0 is perfect ranking).")
        return out
    if "r2" in m:
        return [f"The model explains R² = {m['r2']:.3f} of the variation in {t} on the test data.",
                f"The typical absolute error (MAE) is {m['mae']:,.3f} and the RMSE is {m['rmse']:,.3f}."]
    return [f"Test accuracy is {m['accuracy']:.1%} and macro F1 is {m['f1']:.3f}."]


def importance_chart(run, imp):
    plt.figure(figsize=(7, 3))
    plt.barh(list(imp)[::-1], list(imp.values())[::-1])
    plt.xlabel("drop in test score when the column is shuffled")
    plt.tight_layout()
    plt.savefig(f"{run}/importance.png", dpi=150)
    plt.close()


def technical(s: dict, c: dict) -> None:
    d, run, m, t, task = Doc(c["run"]), c["run"], s["metrics"], s["target"], s["task"]
    clean, feat, P = c["clean"], c["feat"], c["pipeline"]
    binary = task == "classification" and "recall" in m
    counts = clean[t].value_counts().sort_index() if task == "classification" else None
    positive = str(counts.index[1]) if binary else ""
    metric = SCORES.get(c["score"], c["score"])
    features = [x for x in feat if x != t]

    d.head("Technical Report", "Title")
    d.text("Goal: " + s["goal"])
    d.head("1. Summary")
    d.text(f"Task: {task} of the column '{t}'. Selected model: {s['best'].replace('_', ' ')}.")
    d.bullets(findings(s, positive))

    d.head("2. Data")
    d.text(f"The cleaned dataset has {len(clean):,} rows. The model uses {len(features)} input columns: {', '.join(features)}.")
    if counts is not None:
        d.table([[t, "Rows", "Share"]] + [[k, f"{v:,}", f"{v / len(clean):.1%}"] for k, v in counts.items()], "Class distribution")
    if c["quality"]:
        d.table([["Column", "Issue", "Rows", "Recommendation"]]
                + [[col, issue, f"{k} ({pct}%)", advice] for col, issue, k, pct, advice in c["quality"]],
                "Data-quality findings", [4.6 * cm, 3 * cm, 2.4 * cm, 7 * cm])

    d.head("3. Method")
    split = ("The first part of the series is used for development and the last part for testing (time order kept)."
             if task == "timeseries" else
             f"The data is split into development and test sets ({P['test_size']:.0%} test, seed {P['random_state_split']})"
             + (", stratified by class." if task == "classification" else "."))
    d.bullets([split,
               "Missing numbers are filled with the median and then standardised. Missing categories are filled with the most "
               "frequent value and one-hot encoded. These steps are fitted inside each training fold.",
               f"Candidate models are compared by {P['cv_folds']}-fold cross-validation using {metric}.",
               f"The best model is tuned with Optuna ({P['n_trials']} trials). Tuned parameters: "
               + (", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in s["params"].items())
                  or "none, the defaults were kept") + "."])
    if "threshold" in m:
        d.bullets([f"The decision threshold ({m['threshold']:.2f}) is chosen to maximise F1 on out-of-fold predictions "
                   f"from the development data. A case is predicted as {positive} when its probability is at least this value."])
    d.bullets(["The test set is scored once, after all choices are made."])

    d.head("4. Results")
    ranked = sorted(s["scores"].items(), key=lambda kv: -kv[1])
    d.table([["Model", f"Cross-validation {metric}"]]
            + [[k.replace("_", " ") + (" (selected)" if k == s["best"] else ""), f"{v:.4f}"] for k, v in ranked],
            "Model comparison on development data")
    d.table([["Metric", "Validation (development)", "Final test (unseen)"]]
            + [[NAMES[k], f"{s['validation'][k]:.4f}" if k in s["validation"] else "-", f"{m[k]:.4f}"] for k in NAMES if k in m],
            "Performance of the selected model")
    d.figure("diagnostics.png", "Test-set diagnostics: confusion matrix, ROC curve and precision-recall curve." if binary else
             "Test-set diagnostics.")

    rap = c.get("rap")
    if rap:
        d.text(f"Planning compared {len(rap['plans'])} candidate plan(s) on development data, using "
               f"{len(rap['retrieved'])} retrieved item(s). Chosen plan: {rap['chosen']}.")
        d.table([["Plan", "What changes", "Best model", "Score"]]
                + [[r["plan"], r["reason"], r["model"].replace("_", " "), f"{r['score']:.4f}"] for r in rap["plans"]],
                "Candidate plans")

    d.head("5. Analysis")
    if binary:
        hard = (s.get("confusion") or [])
        if hard:
            (tn, fp), (fn, tp) = hard
            d.text(f"Of {tn + fp + fn + tp:,} test cases: {tp:,} true positives, {fn:,} missed positives, "
                   f"{fp:,} false alarms and {tn:,} true negatives.")
            d.text("A higher threshold would reduce false alarms but miss more positive cases. A lower one does the opposite. "
                   "The right balance depends on the cost of each kind of error.")
    imp = c["importance"]
    if imp:
        importance_chart(run, imp)
        d.text("The columns the model relies on most are " + ", ".join(list(imp)[:3]) + ". This shows association, not cause.")
        d.figure("importance.png", "Permutation importance on the test set.")

    d.head("6. Exploratory analysis")
    d.figure("eda.png", "Distributions of the numeric columns.", 11 * cm)
    d.figure("corr.png", "Correlations between numeric columns. Categorical columns are not included.")

    d.head("7. Limitations")
    d.bullets([("The result comes from one time-based split." if task == "timeseries" else "The result comes from one random split and one seed."),
               "Feature importance does not show that changing a value would change the outcome.",
               "Performance on data from another period or population has not been measured."])

    d.head("8. Conclusion")
    if binary:
        d.text(f"The model can help rank and screen cases for review: it finds {m['recall']:.0%} of positive cases, "
               f"but only {m['precision']:.0%} of its flags are correct. It should support a human decision, not replace it, "
               "and should be checked on new labelled data before use.")
    else:
        d.text("Check the model on new data before using it for decisions.")

    d.story.append(PageBreak())
    d.head("Appendix A. Reviewer decisions and agent log", "Heading1")
    d.bullets([f"Round {x['round']}: {x['verdict']} -> {x['next']}. {x['reason']}. Effect: {x['effect']}" for x in s["decisions"]])
    d.bullets([x for x in s["log"] if not x.startswith("narrative:")])
    d.head("Appendix B. Generated code", "Heading1")
    d.text("training.py lists the candidate models. Preprocessing, tuning and testing are done by the application pipeline.")
    for name in ("cleaning.py", "training.py"):
        d.head(name, "Heading3")
        d.code(read(f"{run}/{name}"))
    d.build("report.pdf")


def business(s: dict, c: dict) -> None:
    d, m, t = Doc(c["run"]), s["metrics"], s["target"]
    binary = s["task"] == "classification" and "recall" in m
    positive = str(sorted(c["clean"][t].unique())[1]) if binary else ""
    d.head("Business Report", "Title")
    d.text("Question: " + s["goal"])
    d.head("The short answer")
    if binary:
        share = (c["clean"][t].astype(str) == positive).mean()
        d.text(f"In this data, {share:.0%} of records have {t} = {positive}. The model can help spot them early: "
               f"it finds about {m['recall'] * 10:.0f} out of every 10. About {m['precision'] * 10:.0f} out of every 10 "
               "records it flags really are positive, so each flag should be checked by a person.")
    else:
        d.bullets(findings(s, positive))
    for title, lines in c["business"]:
        d.head(title)
        if title == "What we found":
            group = []
            for line in lines + [""]:
                if line.startswith("  "):
                    left, _, right = line.strip().partition(": ")
                    group.append([left, right])
                    continue
                if group:
                    d.table([["Group", f"Share with {t} = {positive}" if binary else "Result"]] + group, name)
                    group = []
                if line.endswith(":") and "(" in line:
                    name = line.rstrip(":")
                elif line:
                    d.text(line)
        else:
            d.bullets(lines)
    d.build("business_report.pdf")


def build_reports(s: dict, c: dict) -> None:
    technical(s, c)
    business(s, c)
