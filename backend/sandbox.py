"""Sandboxed code execution (AST allow-list + restricted subprocess).

Generated code (e.g. the ``cleaning`` / ``model_selection`` agent code) is
checked statically with :func:`check` and then executed in a subprocess with a
fresh interpreter and no environment. Docker is used when available
(``--network none --read-only``); otherwise a restricted subprocess runs.

Results are exchanged as CSV/JSON only — never pickle.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile

import pandas as pd

ALLOWED = {"pandas", "numpy", "re", "math", "json", "sklearn", "xgboost"}
BANNED = {
    "eval", "exec", "compile", "open", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "input", "__import__", "os", "sys", "io",
    "subprocess", "ctypeslib", "compat", "query", "load", "save", "loadtxt",
    "savetxt", "memmap", "fromfile", "tofile",
}


def check(src: str) -> None:
    """Reject disallowed imports and dangerous attribute / name patterns."""
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(x.split(".")[0] not in ALLOWED for x in names):
                raise ValueError(f"blocked import {names}")
            if isinstance(node, ast.ImportFrom) and any(a.name in BANNED for a in node.names):
                raise ValueError("blocked name")
        name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""
        if name in BANNED or name.startswith(("__", "read_")) or name in {"to_csv", "to_pickle", "to_excel", "to_sql"}:
            raise ValueError(f"blocked: {name}")


REQUIRE_DOCKER = os.environ.get("AQ_DOCKER", "") not in ("", "0")


def _docker_available() -> bool:
    try:
        return subprocess.run(["docker", "image", "inspect", "ds-sandbox"], capture_output=True).returncode == 0
    except OSError:
        return False


DOCKER = REQUIRE_DOCKER and _docker_available()
RUNS = {"docker": 0, "subprocess": 0}   # where generated code actually ran


def execute(code: str, inputs: dict, output: str, harness: str = "") -> str:
    """Run checked ``code`` with ``inputs`` {name: DataFrame}; return the text
    of the requested ``output`` file (CSV/JSON)."""
    check(code)
    if REQUIRE_DOCKER and not DOCKER:
        raise RuntimeError("AQ_DOCKER is set but Docker or the ds-sandbox image is unavailable; refusing to run locally")
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d, 0o777)
        root = "/work" if DOCKER else d
        head = "import pandas as pd, numpy as np, json\n"
        for name, frame in inputs.items():
            frame.to_csv(f"{d}/{name}.csv", index=False)
            head += f"{name} = pd.read_csv({root + '/' + name + '.csv'!r})\n"
        open(f"{d}/main.py", "w").write(head + code + "\n" + harness.replace("OUT", repr(f"{root}/{output}")))
        cmd = (
            ["docker", "run", "--rm", "--network", "none", "--memory", "2g", "--cpus", "2",
             "--pids-limit", "256", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp", "-v", f"{d}:/work",
             "ds-sandbox", "python", "/work/main.py"]
            if DOCKER
            else [sys.executable, "-I", f"{d}/main.py"]
        )
        # On Windows an empty environment breaks the interpreter (winsock service
        # provider, WinError 10106), so non-Docker runs inherit the environment.
        RUNS["docker" if DOCKER else "subprocess"] += 1
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=None)
        if p.returncode:
            raise RuntimeError(p.stderr[-700:])
        return open(f"{d}/{output}").read()


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce any column whose name contains 'date' to datetime."""
    for c in df.columns:
        if "date" in c.lower():
            df[c] = pd.to_datetime(df[c], errors="coerce", format="mixed")
    return df


# Default cleaning code (rule-based; used when the LLM is absent or on review retries).
DEFAULT_CLEAN = """
df = df.drop_duplicates()
for c in df.columns:
    if pd.api.types.is_numeric_dtype(df[c]): continue
    s = df[c].astype(str).str.strip()
    num = s.str.replace(r"[$,]", "", regex=True)
    mult = num.str[-1:].map({"K":1e3,"M":1e6}).fillna(1)
    num = pd.to_numeric(num.str.rstrip("KM"), errors="coerce") * mult
    if num.notna().mean() > 0.9: df[c] = num
    elif "date" in c.lower(): df[c] = pd.to_datetime(s, errors="coerce", format="mixed")
    else: df[c] = s.str.lower().where(df[c].notna(), np.nan)
"""


def sandbox_normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Row-preserving normalisation: strip, lower-case, parse numbers/dates."""
    from io import StringIO
    return pd.read_csv(StringIO(execute(DEFAULT_CLEAN, {"df": df}, "out.csv", "df.to_csv(OUT, index=False)")))
