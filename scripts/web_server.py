"""Web dashboard and training controller for DCASE 2026 Task 2 on port 13003."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import visualize_dcase_training as vdt  # noqa: E402

PROJECT = SCRIPTS_DIR.parent
WORK = vdt.WORK
LOGS_DIR = PROJECT / "logs"
RUNNER_LOG = LOGS_DIR / "train-runner.log"
STATIC_DIR = SCRIPTS_DIR / "static"

app = FastAPI(title="Acoustic Recognition Training Monitor")
WORK.mkdir(parents=True, exist_ok=True)
app.mount("/runs", StaticFiles(directory=str(WORK)), name="runs")

_proc_lock = threading.Lock()
_runner_proc: subprocess.Popen | None = None
_runner_epochs: int | None = None
_runner_started_at: float | None = None
_runner_last_exit: int | None = None


class StartTrainRequest(BaseModel):
    epochs: int = Field(default=100, ge=1, le=500)
    jobs: int = Field(default=4, ge=1, le=8)
    force: bool = Field(default=False)


def _is_run_locked(run_dir: Path) -> bool:
    lock_path = run_dir / ".lock"
    if not lock_path.is_file():
        return False
    try:
        with lock_path.open("a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
            return False
    except BlockingIOError:
        return True
    except OSError:
        return False


def _poll_runner():
    global _runner_proc, _runner_last_exit
    with _proc_lock:
        if _runner_proc is not None:
            ret = _runner_proc.poll()
            if ret is not None:
                _runner_last_exit = ret
                _runner_proc = None
        return _runner_proc, _runner_epochs, _runner_started_at, _runner_last_exit


def _read_log_tail(run_dir: Path, max_lines: int = 120) -> str:
    candidates = [RUNNER_LOG]
    mlog_dir = run_dir / "machine-logs"
    if mlog_dir.is_dir():
        mlogs = sorted(mlog_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        candidates.extend(mlogs[:1])
    for path in candidates:
        if path.is_file():
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                return "\n".join(lines[-max_lines:])
            except OSError:
                continue
    return ""


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/runs")
def list_runs():
    runs = []
    if WORK.is_dir():
        for p in WORK.iterdir():
            if p.is_dir() and p.name.startswith("epochs-"):
                try:
                    ep = int(p.name.removeprefix("epochs-"))
                except ValueError:
                    continue
                runs.append({
                    "name": p.name,
                    "epochs": ep,
                    "running": _is_run_locked(p),
                    "has_summary": (p / "summary.json").is_file(),
                    "mtime": p.stat().st_mtime,
                })
    runs.sort(key=lambda r: (r["running"], r["mtime"]), reverse=True)
    return {"runs": runs}


@app.get("/api/status")
def get_status(epochs: int = 100):
    if epochs < 1:
        raise HTTPException(status_code=400, detail="epochs must be >= 1")
    run_dir = WORK / f"epochs-{epochs}"
    proc, r_epochs, r_started, r_exit = _poll_runner()
    jobs = vdt.active(epochs)
    locked = _is_run_locked(run_dir)
    is_running = locked or bool(jobs) or (proc is not None and r_epochs == epochs)

    machines = []
    completed_count = 0
    for mode, machine in vdt.config():
        name = vdt.name(mode, machine)
        log_csv = run_dir / "logs/baseline" / name / "log.csv"
        history, warnings = vdt.losses(log_csv)
        ok_file = run_dir / "machine-logs" / f"{mode}-{machine}.ok"
        job = jobs.get(machine)
        if ok_file.is_file():
            status = "complete"
            completed_count += 1
        elif job is not None:
            status = "scoring" if job.get("scoring") else "training"
        elif history:
            status = "partial"
        else:
            status = "pending"
        machines.append({
            "mode": mode,
            "machine": machine,
            "status": status,
            "epochs": len(history),
            "target_epochs": epochs,
            "pid": job.get("pid") if job else None,
            "losses": history,
            "latest_loss": history[-1] if history else None,
            "warnings": warnings,
        })

    resources = vdt.telemetry(jobs)

    summary = None
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            summary = None

    metrics = []
    official_summary = None
    snapshot_path = run_dir / "visualizations/snapshot.json"
    if snapshot_path.is_file():
        try:
            snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
            metrics = snap.get("metrics", [])
            official_summary = snap.get("official_score_summary")
        except (OSError, json.JSONDecodeError):
            pass

    return {
        "epochs": epochs,
        "run_name": f"epochs-{epochs}",
        "run_exists": run_dir.is_dir(),
        "is_running": is_running,
        "any_runner_active": proc is not None,
        "runner_epochs": r_epochs,
        "runner_pid": proc.pid if proc is not None else None,
        "runner_started_at": r_started,
        "runner_last_exit": r_exit,
        "completed_machines": completed_count,
        "total_machines": len(machines),
        "machines": machines,
        "resources": resources,
        "summary": summary,
        "metrics": metrics,
        "official_score_summary": official_summary,
        "has_static_report": (run_dir / "visualizations/index.html").is_file(),
        "log_tail": _read_log_tail(run_dir),
    }


@app.post("/api/train/start")
def start_training(req: StartTrainRequest):
    global _runner_proc, _runner_epochs, _runner_started_at, _runner_last_exit
    with _proc_lock:
        if _runner_proc is not None and _runner_proc.poll() is None:
            raise HTTPException(status_code=409, detail=f"Training already running (epochs={_runner_epochs}, pid={_runner_proc.pid})")
        run_dir = WORK / f"epochs-{req.epochs}"
        if _is_run_locked(run_dir):
            raise HTTPException(status_code=409, detail=f"CLI training already holds lock on epochs-{req.epochs}")
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-u", str(SCRIPTS_DIR / "run_dcase_baseline.py"),
            "--epochs", str(req.epochs),
            "--jobs", str(req.jobs),
        ]
        if req.force:
            cmd.append("--force")
        log_fh = RUNNER_LOG.open("w", encoding="utf-8")
        _runner_proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        _runner_epochs = req.epochs
        _runner_started_at = time.time()
        _runner_last_exit = None
        return {"status": "started", "pid": _runner_proc.pid, "epochs": req.epochs, "jobs": req.jobs, "force": req.force}


@app.post("/api/train/stop")
def stop_training():
    global _runner_proc
    with _proc_lock:
        if _runner_proc is None or _runner_proc.poll() is not None:
            raise HTTPException(status_code=404, detail="No UI-managed training process is running")
        try:
            os.killpg(os.getpgid(_runner_proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        return {"status": "stopping", "pid": _runner_proc.pid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=13003)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
