"""Web dashboard, MATLAB figure gallery, AAAI experiment tracker, and training controller on port 13003."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import visualize_dcase_training as vdt  # noqa: E402
from experiment_registry import load_registry, save_registry  # noqa: E402
import lab_data
import lab_iterations

PROJECT = SCRIPTS_DIR.parent
WORK = vdt.WORK
DATASETS_ART = PROJECT / "artifacts/datasets"
EXP_ART = PROJECT / "artifacts/experiments"
SOTA_ART = PROJECT / "artifacts/sota-benchmarks"
RESEARCH_RUNS = Path(os.getenv("ACOUSTIC_RUN_ROOT", PROJECT / "artifacts/research/runs"))
LOGS_DIR = PROJECT / "logs"
RUNNER_LOG = LOGS_DIR / "train-runner.log"
STATIC_DIR = SCRIPTS_DIR / "static"
GPU_HISTORY = Path(os.getenv("ACOUSTIC_GPU_HISTORY", RESEARCH_RUNS.parent / "logs/gpu"))
NUMBERED_REPORT = RESEARCH_RUNS.parent / "reports/aaai-six-directions"
TEMPORAL_REPORT = RESEARCH_RUNS.parent / "reports/aaai-temporal-paradigms"
FREQUENCY_REPORT = RESEARCH_RUNS.parent / "reports/aaai-frequency-refinement"
FIVE_REPORT = RESEARCH_RUNS.parent / "reports/aaai-five-paradigms"
DENSITY_REPORT = RESEARCH_RUNS.parent / "reports/aaai-recording-density"
DEV_PARADIGMS = RESEARCH_RUNS.parent / "reports/aaai-dev-paradigms"
GNL_REPORT = RESEARCH_RUNS.parent / "reports/aaai-gnl"
OFFICIAL_REPLAY = RESEARCH_RUNS.parent / "reports/aaai-official-replay"

for d in (WORK, DATASETS_ART, EXP_ART, SOTA_ART, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Acoustic Recognition AAAI Research & Training Monitor")
app.mount("/runs", StaticFiles(directory=str(WORK)), name="runs")
app.mount("/datasets-artifacts", StaticFiles(directory=str(DATASETS_ART)), name="datasets-artifacts")
app.mount("/experiments-artifacts", StaticFiles(directory=str(EXP_ART)), name="experiments-artifacts")
app.mount("/sota-artifacts", StaticFiles(directory=str(SOTA_ART)), name="sota-artifacts")
app.mount("/lab-ui", StaticFiles(directory=str(STATIC_DIR)), name="lab-ui")

_proc_lock = threading.Lock()
_runner_proc: subprocess.Popen | None = None
_runner_epochs: int | None = None
_runner_started_at: float | None = None
_runner_last_exit: int | None = None


class StartTrainRequest(BaseModel):
    epochs: int = Field(default=100, ge=1, le=500)
    jobs: int = Field(default=4, ge=1, le=8)
    force: bool = Field(default=False)


class StartSotaRequest(BaseModel):
    model: str = Field(default="all")
    epochs: int = Field(default=15, ge=1, le=200)


class NoteUpdateRequest(BaseModel):
    exp_id: str
    notes: str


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
    return FileResponse(STATIC_DIR / "lab.html", headers={"Cache-Control": "no-cache"})


@app.get("/legacy")
def legacy():
    return FileResponse(STATIC_DIR / "index.html")


def lab_items():
    proc, epochs, *_ = _poll_runner()
    active = epochs if proc and any("run_sota_benchmark.py" in arg for arg in proc.args) else None
    return lab_data.catalog(RESEARCH_RUNS, WORK, SOTA_ART, _is_run_locked, active)


@app.get("/api/lab/overview")
def lab_overview():
    return {"runs": [meta for meta, _ in lab_items()], "gpu": lab_data.gpu_history(GPU_HISTORY)}


@app.get("/api/lab/dev-iterations")
def dev_iterations():
    return lab_iterations.snapshot(RESEARCH_RUNS / "dcase2026/dev", DEV_PARADIGMS)


@app.get("/api/lab/gnl")
def gnl_overview():
    return {"transfer":list(lab_data.read_csv(GNL_REPORT/"transfer-summary.csv")),
            "official":list(lab_data.read_csv(GNL_REPORT/"official-fusion-summary.csv")),
            "official_machines":list(lab_data.read_csv(GNL_REPORT/"official-fusion-per-machine.csv")),
            "gnl_eval":list(lab_data.read_csv(GNL_REPORT/"official-gnl-scores.csv")),
            "splits":list(lab_data.read_csv(GNL_REPORT/"official-dataset-split.csv")),
            "training":[{"run":p.parent.name,**lab_data.read_json(p,{})} for p in sorted(GNL_REPORT.glob("adapters/*/progress.json"))]}


@app.get("/api/lab/gnl/{filename}")
def gnl_export(filename: Literal["transfer-summary.csv","transfer-domains.csv","official-archives.csv",
                                "official-dataset-split.csv","official-fusion-summary.csv","official-fusion-per-machine.csv",
                                "official-fusion-seeds.csv","official-gnl-scores.csv","official-gnl-per-machine.csv"]):
    path=GNL_REPORT/filename
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path,media_type="text/csv",filename=filename)


@app.get("/api/lab/official-replay")
def official_replay():
    rows=list(lab_data.read_csv(OFFICIAL_REPLAY/"all-methods-eval-coverage.csv"))
    groups={}
    for r in rows:
        entry=groups.setdefault(r["method"],{"method":r["method"],"expected":0,"complete":0,"issues":[]})
        entry["expected"]+=1
        if r["status"]=="complete":
            entry["complete"]+=1
        elif r["status"] not in ("queued","running"):
            entry["issues"].append({"seed":r["seed"],"status":r["status"],"error":r["error"]})
    return {"coverage":list(groups.values()),
            "leaderboard":lab_data.read_json(OFFICIAL_REPLAY/"leaderboard.json",[])}


@app.get("/api/lab/official-replay/{filename}")
def official_replay_export(filename: Literal["all-methods-dev.csv","all-methods-eval.csv",
                                             "all-methods-eval-per-machine.csv","all-methods-eval-coverage.csv",
                                             "leaderboard-auc.csv","leaderboard-domains.csv","leaderboard-threshold.csv",
                                             "leaderboard-auc.tex","leaderboard-domains.tex","leaderboard-threshold.tex"]):
    path=OFFICIAL_REPLAY/filename
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path,media_type="text/csv" if filename.endswith(".csv") else "application/x-tex",filename=filename)


@app.get("/api/lab/dev-spectra")
def dev_spectra(machine: Literal["ToyCar", "ToyCarEmu", "bearingEmu", "fan", "gearboxEmu", "sliderEmu", "valveEmu"]="bearingEmu",
               domain: Literal["source","target"]="source", channel: Literal["0","1"]="0",
               focus: Literal["miss","false_alarm"]="miss", run: str="", asset: Literal["case","comparison","forecast"]="case"):
    root = RESEARCH_RUNS / "dcase2026/dev"
    predictors = sorted(root.glob("*_P1-StereoSpectrum-transition_ar-Future_s42"), reverse=True)
    predictor = next((p for p in predictors if (p/"checkpoints").is_dir() and (p/"summary.json").is_file()), None)
    if predictor is None:
        raise HTTPException(404, "尚无带权重的 P1 诊断运行")
    if run and (Path(run).name != run or run in {".",".."}):
        raise HTTPException(404)
    chosen = root / run if run else predictor
    if not (chosen/"summary.json").is_file() or not (chosen/"predictions.csv").is_file():
        raise HTTPException(404, "该运行尚无 Dev 逐录音结果")
    base = DEV_PARADIGMS / "spectra" / "window-traces" / predictor.name / chosen.name / machine
    base.mkdir(parents=True, exist_ok=True)
    dest = base / f"{domain}-ch{channel}-{focus}"
    with (base / (dest.name+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            python = os.getenv("ACOUSTIC_DIAGNOSTIC_PYTHON", str(RESEARCH_RUNS.parent/"nassl-env/bin/python"))
            with tempfile.TemporaryDirectory(dir=base) as tmp:
                output = Path(tmp)/"case"
                subprocess.run([python, str(SCRIPTS_DIR/"render_dev_spectra.py"), str(chosen),str(predictor),str(output),
                                machine,domain,focus,channel], check=True, cwd=PROJECT,
                               env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"2"})
                output.rename(dest)
    return FileResponse(dest/("case.json" if asset=="case" else asset+".png"))


@app.get("/api/lab/dev-diagnostic-plot")
def dev_diagnostic_plot(run: str, machine: Literal["ToyCar","ToyCarEmu","bearingEmu","fan","gearboxEmu","sliderEmu","valveEmu"]):
    if Path(run).name!=run or run in {"",".",".."}:
        raise HTTPException(404)
    path=RESEARCH_RUNS/"dcase2026/dev"/run
    if not (path/"predictions.csv").is_file():
        raise HTTPException(404)
    folder=DEV_PARADIGMS/"diagnostics"/"with-validation"/run
    folder.mkdir(parents=True,exist_ok=True)
    plot=folder/(machine+".png")
    with (folder/(machine+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not plot.exists():
            python=os.getenv("ACOUSTIC_DIAGNOSTIC_PYTHON",str(RESEARCH_RUNS.parent/"nassl-env/bin/python"))
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                pending=Path(tmp)/plot.name
                subprocess.run([python,str(SCRIPTS_DIR/"diagnose_crisp.py"),str(path),str(pending),
                               "--machine",machine,"--frequency",str(DEV_PARADIGMS/"frequency-e6-seed42.csv")],
                               cwd=PROJECT,check=True,env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"2"})
                pending.rename(plot)
    return FileResponse(plot)


@app.get("/api/lab/dev-reports/{filename}")
def dev_report(filename: Literal["comparison.csv","metrics-per-machine-and-seed.csv","forecast-error-audit.csv",
                                  "domain-diagnostics.csv","frequency-e6-seed42.csv","counterfactual-calibration-audit.csv"]):
    path=DEV_PARADIGMS/filename
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path,media_type="text/csv",filename=filename)


@app.get("/api/lab/run")
def lab_run(key: str):
    for meta, path in lab_items():
        if meta["key"] == key:
            return lab_data.lab_detail(meta, path, vdt.config, vdt.name, vdt.active)
    raise HTTPException(status_code=404)


@app.get("/api/lab/gpu")
def lab_gpu(start: str, end: str):
    return lab_data.gpu_history(GPU_HISTORY, start, end)


@app.get("/api/lab/distribution")
def lab_distribution(key: str, machine: str | None = None):
    for meta, path in lab_items():
        if meta["key"] == key:
            return lab_data.distribution(path, machine)
    raise HTTPException(status_code=404)


@app.get("/api/lab/domains.tex")
def lab_domain_export(key: str):
    for meta, path in lab_items():
        if meta["key"] == key:
            rows = list(lab_data.saved_metrics(meta, path))
            if rows:
                return Response(lab_data.domain_latex(meta, rows), media_type="application/x-tex",
                                headers={"Content-Disposition": 'attachment; filename="machine-scores.tex"'})
            break
    raise HTTPException(status_code=404)


@app.get("/api/lab/table")
def lab_table(dataset: Literal["dcase2026", "dcase2025", "mimii_due"] = "dcase2026",
              split: Literal["dev", "eval"] = "dev", metric: str = "omega", format: str = "json",
              study: Literal["all", "numbered", "temporal", "frequency", "five", "density", "dev_iterations","crisp","gnl"] = "all"):
    if metric not in lab_data.METRICS:
        raise HTTPException(status_code=422, detail="Unknown metric")
    table = lab_data.paper_rows(lab_items(), dataset, split, metric)
    if study == "numbered" and dataset == "dcase2026":
        manifest = NUMBERED_REPORT / "selected-numbered.json"
        methods = lab_data.read_json(manifest, {})
        labels = {name: number for number, name in methods.items()}
        rows = [row for row in table["rows"] if row["method"] in labels]
        for row in rows:
            number = labels[row["method"]]
            if not row["method"].startswith(number):
                row["method"] = f'{number} / {row["method"]}'
        table["rows"] = rows
        table["report_ready"] = (NUMBERED_REPORT / "numbered-and-direction-metrics.csv").is_file()
    if study in ("temporal", "frequency", "five", "density") and dataset == "dcase2026":
        report = {"temporal": TEMPORAL_REPORT, "frequency": FREQUENCY_REPORT, "five": FIVE_REPORT,
                  "density": DENSITY_REPORT}[study]
        manifest = report / "comparison.csv"
        methods = {row["method"] for row in lab_data.read_csv(manifest) if row["split"] == split}
        table["rows"] = [row for row in table["rows"] if row["method"] in methods]
        table["report_ready"] = manifest.is_file()
    if study in ("dev_iterations","crisp"):
        methods = set(lab_iterations.PREVIOUS) | {f.stem for f in (DEV_PARADIGMS / "configs").glob("*.toml")}
        if study=="crisp":
            prefixes=("R0-","R1-","R1f-","R1tf-","R2-","R2f-","R3-","R3a-","R4-","R4a-","R5-","R6-",
                      "U1-","U2-","U3-","U4-","U5-","U5d-","U5m-","U6-","P2-NA-BEATs-ConditionalFlowDiff",
                      "P3-CRISP-","P4-CRISP-","P5-NA-BEATs-ConditionalBandManifold",
                      "P5-NA-BEATs-DomainStabilityWeightedBands")
            methods={name for name in methods if name.startswith(prefixes)}|{
                "NA-BEATs-DomainContrastive-FrequencyKNN","Fusion-NA-BEATs-CyclicStereo-Density"}
        table["rows"] = [row for row in table["rows"] if row["method"] in methods and split == "dev" and dataset == "dcase2026"]
    if study=="gnl":
        table["rows"]=[r for r in table["rows"] if r["method"].startswith("G1-") or r["method"]=="R6-NormalStability-CyclicStereo"]
    if format in ("csv", "tex"):
        body = lab_data.table_csv(table) if format == "csv" else lab_data.table_latex(table)
        return Response(body, media_type="text/csv" if format == "csv" else "application/x-tex",
                        headers={"Content-Disposition": f'attachment; filename="acoustic-results.{format}"'})
    return table


@app.get("/api/lab/numbered/{filename}")
def numbered_report(filename: Literal["numbered-and-direction-metrics.csv", "metrics-per-machine-and-seed.csv",
                                      "selected-training-convergence.csv", "input-output-audit.csv"]):
    path = NUMBERED_REPORT / filename
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="text/csv", filename=filename)


@app.get("/api/lab/temporal/{filename}")
def temporal_report(filename: Literal["comparison.csv", "metrics-per-machine-and-seed.csv",
                                       "training-stopping.csv", "input-output-audit.csv"]):
    path = TEMPORAL_REPORT / filename
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="text/csv", filename=filename)


@app.get("/api/lab/frequency/{filename}")
def frequency_report(filename: Literal["comparison.csv", "metrics-per-machine-and-seed.csv", "training-stopping.csv",
                                        "paired-deltas.csv", "input-output-audit.csv", "dev-bad-cases.csv",
                                        "eval-bad-cases.csv", "dev-domain-errors.csv", "eval-domain-errors.csv",
                                        "dev-case-recovery.csv", "eval-case-recovery.csv",
                                        "dev-bad-case-band-summary.csv", "dev-bad-case-bands.csv"]):
    path = FREQUENCY_REPORT / filename
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="text/csv", filename=filename)


@app.get("/api/lab/five/{filename}")
def five_report(filename: Literal["comparison.csv", "metrics-per-machine-and-seed.csv", "training-stopping.csv",
                                  "optimization.csv", "paired-deltas.csv", "input-output-audit.csv", "intervention-diagnostics.csv",
                                  "semantic-evidence.csv"]):
    path = FIVE_REPORT / filename
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="text/csv", filename=filename)


@app.get("/api/lab/density/{filename}")
def density_report(filename: Literal["comparison.csv", "metrics-per-machine-and-seed.csv", "training-stopping.csv",
                                     "paired-deltas.csv", "domain-errors.csv", "bad-cases.csv", "input-output-audit.csv"]):
    path = DENSITY_REPORT / filename
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="text/csv", filename=filename)


@app.get("/research")
def research():
    return FileResponse(STATIC_DIR / "research.html")


@app.get("/api/research")
def research_runs():
    from acoustic_recognition.experiment import reports

    return reports(RESEARCH_RUNS)


@app.get("/api/research/{dataset}/{split}/{run_id}/{filename}")
def research_csv(dataset: str, split: str, run_id: str, filename: str):
    if filename not in ("metrics.csv", "predictions.csv", "history.csv", "split_manifest.csv", "events.jsonl",
                        "calibration.csv", "validation_scores.csv"):
        raise HTTPException(status_code=404)
    path = (RESEARCH_RUNS / dataset / split / run_id / filename).resolve()
    if not path.is_relative_to(RESEARCH_RUNS.resolve()) or not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="application/x-ndjson" if filename == "events.jsonl" else "text/csv",
                        filename=filename)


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


@app.get("/api/datasets")
def get_datasets():
    p = DATASETS_ART / "dataset_summary.json"
    if not p.is_file():
        return {"datasets": {}, "figures": {"overview": [], "acoustics": []}}
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/experiments")
def get_experiments():
    exps = load_registry()
    figs = sorted([p.name for p in (EXP_ART / "figures").glob("*.png")]) if (EXP_ART / "figures").is_dir() else []
    return {"experiments": exps, "figures": figs}


@app.post("/api/experiments/note")
def update_experiment_note(req: NoteUpdateRequest):
    exps = load_registry()
    found = False
    for e in exps:
        if e.get("id") == req.exp_id:
            e["notes"] = req.notes
            found = True
            break
    if not found:
        raise HTTPException(status_code=404, detail="Experiment not found")
    save_registry(exps)
    return {"status": "updated"}


@app.get("/api/figures")
def get_figures():
    groups = []
    # Baseline runs
    if WORK.is_dir():
        for p in sorted(WORK.iterdir(), reverse=True):
            mfig = p / "matlab_figures"
            if p.is_dir() and mfig.is_dir():
                pngs = sorted([f.name for f in mfig.glob("*.png")])
                if pngs:
                    groups.append({
                        "id": f"baseline-{p.name}",
                        "label": f"DCASE Official AE ({p.name})",
                        "base_url": f"/runs/{p.name}/matlab_figures",
                        "figures": pngs,
                    })
    # SOTA runs
    if SOTA_ART.is_dir():
        for p in sorted(SOTA_ART.iterdir()):
            mfig = p / "matlab_figures"
            if p.is_dir() and mfig.is_dir():
                pngs = sorted([f.name for f in mfig.glob("*.png")])
                if pngs:
                    groups.append({
                        "id": f"sota-{p.name}",
                        "label": f"{p.name}",
                        "base_url": f"/sota-artifacts/{p.name}/matlab_figures",
                        "figures": pngs,
                    })
    return {"groups": groups}


@app.post("/api/train/start")
def start_training(req: StartTrainRequest):
    global _runner_proc, _runner_epochs, _runner_started_at, _runner_last_exit
    with _proc_lock:
        if _runner_proc is not None and _runner_proc.poll() is None:
            raise HTTPException(status_code=409, detail=f"Training already running (pid={_runner_proc.pid})")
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


@app.post("/api/sota/run")
def start_sota(req: StartSotaRequest):
    global _runner_proc, _runner_epochs, _runner_started_at, _runner_last_exit
    with _proc_lock:
        if _runner_proc is not None and _runner_proc.poll() is None:
            raise HTTPException(status_code=409, detail=f"A training process is already running (pid={_runner_proc.pid})")
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-u", str(SCRIPTS_DIR / "run_sota_benchmark.py"),
            "--model", req.model,
            "--epochs", str(req.epochs),
        ]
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
        return {"status": "started", "pid": _runner_proc.pid, "model": req.model, "epochs": req.epochs}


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
