#!/usr/bin/env python
"""Run the ten supplied CSV benchmarks through TeamX's HTTP API.

IMPORTANT: Run this client on the Windows host, not inside the sandbox
container. TeamX's Flask server remains on the host (default port 5000); when
that server is started with start_docker.bat, generated-code execution is
handled by the ds-sandbox Docker image.

Example:
  python scripts/run_csv_suite.py --datasets-dir "..\\csv test" --require-docker
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:
    raise SystemExit("Missing dependency 'requests'. Install it with: python -m pip install requests")

TARGETS = {
    "credit_card_fraud": "is_fraud",
    "diabetes_risk": "diabetes",
    "employee_attrition": "left_company",
    "heart_disease": "heart_disease",
    "hotel_cancellation": "canceled",
    "insurance_claim": "claim_filed",
    "loan_default": "default",
    "machine_failure": "failure",
    "marketing_response": "responded",
    "student_dropout": "dropout",
}

GOALS = {
    "credit_card_fraud": "Predict whether a financial transaction is fraudulent using transaction characteristics. Target column: is_fraud.",
    "diabetes_risk": "Predict whether a patient has diabetes using demographic and health measurements. Target column: diabetes.",
    "employee_attrition": "Predict whether an employee will leave the company using employment and satisfaction information. Target column: left_company.",
    "heart_disease": "Predict whether a patient has heart disease using clinical and lifestyle features. Target column: heart_disease.",
    "hotel_cancellation": "Predict whether a hotel booking will be canceled using booking characteristics. Target column: canceled.",
    "insurance_claim": "Predict whether an insurance policy will have a filed claim using driver, vehicle and policy information. Target column: claim_filed.",
    "loan_default": "Predict whether a loan applicant will default using financial and applicant characteristics. Target column: default.",
    "machine_failure": "Predict whether an industrial machine will fail using sensor and maintenance features. Target column: failure.",
    "marketing_response": "Predict whether a customer will respond to a marketing campaign using customer and campaign features. Target column: responded.",
    "student_dropout": "Predict whether a student will drop out using academic and student characteristics. Target column: dropout.",
}

TERMINAL = {"completed", "failed", "needs_input", "incomplete", "cancelled", "canceled"}


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "dataset"


def request_json(session: requests.Session, method: str, url: str, **kwargs) -> dict[str, Any]:
    timeout = kwargs.pop("timeout", 60)
    response = session.request(method, url, timeout=timeout, **kwargs)
    try:
        body = response.json()
    except ValueError:
        body = {"raw_response": response.text[:2000]}
    if not response.ok:
        raise RuntimeError(f"{method} {url} returned HTTP {response.status_code}: {body}")
    if not isinstance(body, dict):
        raise RuntimeError(f"{method} {url} returned unexpected JSON type: {type(body).__name__}")
    return body


def check_docker(image: str) -> None:
    """Check the Docker daemon and the sandbox image expected by start_docker.bat."""
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("Docker CLI was not found. Install/start Docker Desktop and add docker to PATH.")

    info = subprocess.run([docker, "info"], capture_output=True, text=True, timeout=30)
    if info.returncode != 0:
        detail = (info.stderr or info.stdout).strip()[-1200:]
        raise RuntimeError("Docker daemon is not available. Start Docker Desktop first. " + detail)

    inspect = subprocess.run(
        [docker, "image", "inspect", image], capture_output=True, text=True, timeout=30
    )
    if inspect.returncode != 0:
        raise RuntimeError(
            f"Docker image '{image}' is missing. From the TeamX project folder, run start_docker.bat "
            "once to build the sandbox image."
        )
    print(f"Docker: ready | sandbox image: {image}")


def download_artifact(session: requests.Session, base_url: str, rid: str,
                      artifact: str, destination: Path) -> bool:
    url = f"{base_url}/api/runs/{rid}/file/{artifact}"
    try:
        response = session.get(url, timeout=120)
        if response.status_code != 200:
            return False
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(response.content)
        return True
    except requests.RequestException:
        return False


def discover_datasets(dataset_root: Path) -> list[tuple[str, Path, Path]]:
    found: list[tuple[str, Path, Path]] = []
    for name in TARGETS:
        folder = dataset_root / name
        train = folder / f"{name}_train.csv"
        pred = folder / f"{name}_prediction_test.csv"
        if not train.exists() and folder.exists():
            matches = sorted(folder.glob("*_train.csv"))
            if matches:
                train = matches[0]
        if not pred.exists() and folder.exists():
            matches = sorted(folder.glob("*_prediction_test.csv"))
            if matches:
                pred = matches[0]
        if not train.is_file():
            print(f"[SKIP] {name}: training CSV not found at {train}")
            continue
        found.append((name, train, pred))
    return found


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the ten CSV examples through TeamX's web API (with Docker sandbox checks)."
    )
    parser.add_argument("--datasets-dir", required=True,
                        help='Host path to the extracted "csv test" folder.')
    parser.add_argument("--base-url", default="http://127.0.0.1:5001",
                        help="TeamX Flask API URL (default: http://127.0.0.1:5001).")
    parser.add_argument("--timeout-minutes", type=float, default=90,
                        help="Maximum wait per dataset (default: 90 minutes).")
    parser.add_argument("--poll-seconds", type=float, default=3,
                        help="Polling interval (default: 3 seconds).")
    parser.add_argument("--output-dir", default="results/csv_suite",
                        help="Host folder for run records, logs, predictions and reports.")
    parser.add_argument("--skip-predictions", action="store_true",
                        help="Do not submit the paired prediction_test CSV files.")
    parser.add_argument("--list-only", action="store_true",
                        help="List detected CSV pairs without contacting TeamX or Docker.")
    parser.add_argument("--start-from", default="",
                        help="Optional dataset key, e.g. heart_disease.")
    parser.add_argument("--require-docker", action="store_true",
                        help="Require Docker daemon and sandbox image before starting (recommended with start_docker.bat).")
    parser.add_argument("--docker-image", default="ds-sandbox",
                        help="Sandbox image built by start_docker.bat (default: ds-sandbox).")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    dataset_root = Path(args.datasets_dir).expanduser().resolve()
    if not dataset_root.is_dir():
        print(f"Dataset folder does not exist: {dataset_root}", file=sys.stderr)
        return 2

    datasets = discover_datasets(dataset_root)
    if not datasets:
        print("No training datasets found. Expected folders such as credit_card_fraud/*.csv", file=sys.stderr)
        return 2
    if args.start_from:
        names = [item[0] for item in datasets]
        if args.start_from not in names:
            print(f"--start-from must be one of: {', '.join(names)}", file=sys.stderr)
            return 2
        datasets = datasets[names.index(args.start_from):]

    if args.list_only:
        for name, train, pred in datasets:
            print(f"{name}: train={train} | prediction_test={pred if pred.is_file() else 'NOT FOUND'} | target={TARGETS[name]}")
        print(f"Found {len(datasets)} training datasets.")
        return 0

    if args.require_docker:
        try:
            check_docker(args.docker_image)
        except Exception as exc:
            print(f"Docker preflight failed: {exc}", file=sys.stderr)
            return 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = Path(args.output_dir).expanduser().resolve() / f"run_{stamp}"
    for folder in ("runs", "predictions", "reports"):
        (output_root / folder).mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "TeamX-CSV-Suite/2.0-Docker"})

    try:
        settings = request_json(session, "GET", f"{base_url}/api/settings", timeout=20)
    except Exception as exc:
        print(f"Cannot reach TeamX API at {base_url}: {exc}", file=sys.stderr)
        print("Start the TeamX server first. For Docker sandbox execution, use start_docker.bat.", file=sys.stderr)
        return 2

    write_json(output_root / "server_settings.json", settings)
    write_json(output_root / "runner_environment.json", {
        "base_url": base_url,
        "docker_required": args.require_docker,
        "docker_image": args.docker_image if args.require_docker else None,
        "datasets_root": str(dataset_root),
        "output_root": str(output_root),
        "note": "The runner sends CSVs to the host Flask API. Docker is used by the server for sandboxed code execution.",
    })

    print(f"TeamX API: {base_url}")
    print(f"Datasets: {len(datasets)}")
    print(f"Output: {output_root}")
    if args.require_docker:
        print("Docker preflight passed. Ensure the TeamX server itself was started via start_docker.bat (AQ_DOCKER=1).")
    print("Runs are sequential because TeamX's backend serializes pipeline execution.")

    summaries: list[dict[str, Any]] = []
    for index, (name, train_path, prediction_path) in enumerate(datasets, 1):
        target, goal = TARGETS[name], GOALS[name]
        run_folder = output_root / "runs" / safe_name(name)
        run_folder.mkdir(parents=True, exist_ok=True)
        print(f"\n[{index}/{len(datasets)}] {name} | target={target}")

        row: dict[str, Any] = {
            "dataset": name, "target_expected": target, "train_csv": str(train_path),
            "prediction_csv": str(prediction_path) if prediction_path.is_file() else "",
            "status": "not_started", "run_id": "", "detected_target": "", "task": "",
            "best_model": "", "metric": "", "metrics": {}, "scores": {},
            "validation": {}, "review": "", "warnings": [], "elapsed_seconds": None,
            "needs_input_resolved": False, "prediction_rows": 0, "error": "",
            "prediction_error": "",
        }
        started = time.monotonic()
        try:
            with train_path.open("rb") as file_obj:
                created = request_json(
                    session, "POST", f"{base_url}/api/runs",
                    files={"file": (train_path.name, file_obj, "text/csv")},
                    data={"goal": goal, "target": ""}, timeout=180,
                )
            rid = str(created["id"])
            row["run_id"] = rid
            write_json(run_folder / "created.json", created)

            deadline = time.monotonic() + args.timeout_minutes * 60
            last_status: str | None = None
            resumed = False
            run_data: dict[str, Any] = {}
            while time.monotonic() < deadline:
                run_data = request_json(session, "GET", f"{base_url}/api/runs/{rid}", timeout=60)
                status = str(run_data.get("status", "unknown")).lower()
                if status != last_status:
                    print(f"  status: {status}")
                    last_status = status

                if status == "needs_input" and not resumed:
                    print(f"  supervisor requested target; resuming with '{target}'")
                    request_json(session, "POST", f"{base_url}/api/runs/{rid}/resume",
                                 json={"target": target}, timeout=60)
                    resumed = True
                    row["needs_input_resolved"] = True
                    time.sleep(1)
                    continue
                if status in {"completed", "failed"}:
                    break
                if status in {"incomplete", "cancelled", "canceled"}:
                    row["error"] = f"Run entered terminal state '{status}'."
                    break
                time.sleep(max(0.5, args.poll_seconds))
            else:
                row["error"] = f"Timed out after {args.timeout_minutes} minutes."
                run_data = request_json(session, "GET", f"{base_url}/api/runs/{rid}")

            row.update({
                "status": str(run_data.get("status", "unknown")),
                "detected_target": run_data.get("target", ""),
                "task": run_data.get("task", ""),
                "best_model": run_data.get("best", ""),
                "metric": run_data.get("metric", ""),
                "metrics": run_data.get("metrics", {}) or {},
                "scores": run_data.get("scores", {}) or {},
                "validation": run_data.get("validation", {}) or {},
                "review": run_data.get("review", "") or "",
                "warnings": run_data.get("warnings", []) or [],
                "elapsed_seconds": round(time.monotonic() - started, 2),
            })
            if run_data.get("error"):
                row["error"] = str(run_data["error"])

            write_json(run_folder / "run_result.json", run_data)
            (run_folder / "workflow_log.txt").write_text("\n".join(run_data.get("log", []) or []), encoding="utf-8")
            for filename, key in (("workflow_steps.json", "steps"), ("decisions.json", "decisions"),
                                  ("profile.json", "profile"), ("warnings.json", "warnings"),
                                  ("checks.json", "checks"), ("plan.json", "plan")):
                write_json(run_folder / filename, run_data.get(key, [] if key != "checks" and key != "plan" else {}))

            if row["status"] == "completed":
                artifacts = ("report.pdf", "business_report.pdf", "diagnostics.png", "eda.png",
                             "corr.png", "cleaning.py", "training.py", "classes.txt")
                for artifact in artifacts:
                    destination = output_root / "reports" / f"{safe_name(name)}_{artifact}"
                    if download_artifact(session, base_url, rid, artifact, destination):
                        print(f"  saved artifact: {destination.name}")

                if not args.skip_predictions and prediction_path.is_file():
                    try:
                        with prediction_path.open("rb") as file_obj:
                            pred_response = session.post(
                                f"{base_url}/api/runs/{rid}/predict",
                                files={"file": (prediction_path.name, file_obj, "text/csv")}, timeout=300,
                            )
                        if pred_response.ok:
                            pred_data = pred_response.json()
                            write_json(output_root / "predictions" / f"{safe_name(name)}_prediction_response.json", pred_data)
                            columns, values = pred_data.get("columns", []), pred_data.get("rows", [])
                            if columns:
                                import pandas as pd
                                pd.DataFrame(values, columns=columns).to_csv(
                                    output_root / "predictions" / f"{safe_name(name)}_predictions.csv", index=False
                                )
                            row["prediction_rows"] = int(pred_data.get("total", len(values)))
                            print(f"  prediction rows saved: {row['prediction_rows']}")
                        else:
                            row["prediction_error"] = f"HTTP {pred_response.status_code}: {pred_response.text[:1000]}"
                    except Exception as exc:
                        row["prediction_error"] = str(exc)
            else:
                print(f"  run did not complete: {row['status']}")

        except KeyboardInterrupt:
            row["status"] = "interrupted"
            row["error"] = "Interrupted by user."
            row["elapsed_seconds"] = round(time.monotonic() - started, 2)
            summaries.append(row)
            write_json(output_root / "summary.json", summaries)
            break
        except Exception as exc:
            row["status"] = "script_error"
            row["error"] = str(exc)
            row["elapsed_seconds"] = round(time.monotonic() - started, 2)
            print(f"  ERROR: {exc}", file=sys.stderr)

        summaries.append(row)
        write_json(output_root / "summary.json", summaries)
        print(f"  finished: {row['status']} ({row['elapsed_seconds']} sec)")

    write_json(output_root / "summary.json", summaries)
    csv_path = output_root / "summary.csv"
    fields = ["dataset", "run_id", "status", "target_expected", "detected_target", "task",
              "best_model", "metric", "metrics", "scores", "validation", "review", "warnings",
              "elapsed_seconds", "needs_input_resolved", "prediction_rows", "prediction_error", "error"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for item in summaries:
            serializable = dict(item)
            for key in ("metrics", "scores", "validation", "warnings"):
                serializable[key] = json.dumps(serializable.get(key, {}), ensure_ascii=False)
            writer.writerow(serializable)

    completed = sum(item.get("status") == "completed" for item in summaries)
    print("\n" + "=" * 68)
    print(f"CSV suite finished: {completed}/{len(summaries)} completed; {len(summaries) - completed} not completed.")
    print(f"Summary CSV: {csv_path}")
    print(f"Detailed outputs: {output_root}")
    print("Note: prediction_test files contain features only; saved predictions have no ground-truth scoring.")
    return 0 if completed == len(datasets) else 1


if __name__ == "__main__":
    raise SystemExit(main())
