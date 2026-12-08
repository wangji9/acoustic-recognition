"""Read live and archived acoustic runs and export paper tables."""

from collections import defaultdict, deque
import csv
import io
import json
from math import isfinite
from pathlib import Path
from statistics import harmonic_mean, mean, stdev


METRICS = ("auc_source", "auc_target", "pauc", "omega")
METRIC_NAMES = {"auc_source": "Source AUC", "auc_target": "Target AUC", "pauc": "pAUC", "omega": "Omega"}
LEGACY_METHODS = {
    "convae-se": "ConvAE-SE (historical)",
    "resnet-sc-adacos": "ResNet-SC-AdaCos (joint Dev/Eval)",
}


def read_json(path, fallback=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else fallback


def read_csv(path):
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as stream:
            yield from csv.DictReader(stream)


def jsonl(path, tail=None):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        lines = deque(stream, maxlen=tail) if tail else list(stream)
    return [json.loads(line) for line in lines if line.endswith("\n")]


def gpu_history(directory):
    files = sorted(directory.glob("*.jsonl"))[-2:]
    return [row for file in files for row in jsonl(file, 240)][-240:]


def catalog(run_root, official_root, legacy_root, lock_status, active_legacy):
    for path in sorted(run_root.glob("*/*/*/run.json"), key=lambda p: p.parent.name, reverse=True):
        meta = read_json(path)
        path = path.parent
        progress = read_json(path / "progress.json")
        status = meta["status"]
        if status == "running" and meta.get("pid") and Path("/proc").is_dir():
            if not Path(f"/proc/{meta['pid']}").is_dir():
                status = "interrupted"
        summary = read_json(path / "summary.json", {})
        yield {**meta, **summary, "status": status, "key": f"run/{path.relative_to(run_root).as_posix()}",
               "protocol": "section", "progress": progress}, path

    for path in sorted(official_root.glob("epochs-*")):
        if not path.name.removeprefix("epochs-").isdigit():
            continue
        complete = (path / "summary.json").is_file()
        yield {"key": f"official/{path.name}", "experiment": "Official AE", "dataset": "dcase2026",
               "split": "dev / eval", "seed": 13711, "epochs": int(path.name.split("-")[-1]),
               "status": "running" if lock_status(path) else "complete" if complete else "partial",
               "protocol": "official", "note": "Official Dense AE with per-machine fitting and window-level validation."}, path

    for path in sorted(legacy_root.glob("*-e*")):
        method, _, epochs = path.name.rpartition("-e")
        if method not in LEGACY_METHODS or not epochs.isdigit():
            continue
        complete = (path / "summary.json").is_file()
        current = active_legacy == int(epochs)
        note = ("Historical joint training used normal clips from both Dev and Eval machine types. "
                "Scoring used cosine prototypes.") if method.startswith("resnet") else "Historical per-machine ConvAE-SE."
        yield {"key": f"legacy/{path.name}", "experiment": LEGACY_METHODS[method], "dataset": "dcase2026",
               "split": "joint" if method.startswith("resnet") else "dev / eval",
               "epochs": int(epochs), "seed": None, "status": "running" if current else
               "complete" if complete else "partial", "note": note,
               "protocol": "joint" if method.startswith("resnet") else "legacy"}, path


def saved_metrics(meta, path):
    if meta["protocol"] == "section":
        for row in read_csv(path / "metrics.csv"):
            yield {**row, **{key: float(row[key]) for key in METRICS[:3]},
                   "split": meta["split"], "score": "", "clips": int(row["clips"])}
        return
    rows = (read_csv(path / "visualizations/metrics.csv") if meta["protocol"] == "official"
            else read_json(path / "metrics_records.json", []))
    for row in rows:
        score = "cosine" if meta["protocol"] == "joint" else row["score"]
        yield {"machine": row["machine"], "section": "00", "split": row["mode"], "score": score,
               "auc_source": float(row["AUCsource"]), "auc_target": float(row["AUCtarget"]),
               "pauc": float(row["pAUC"]), "clips": int(row["samples"])}


def lab_detail(meta, path, legacy_machines, legacy_name, active_official):
    curves, events = defaultdict(list), []
    metrics = []
    if meta["protocol"] == "section":
        events = jsonl(path / "events.jsonl")
        old_history = read_csv(path / "history.csv") if not events else ()
        for row in old_history:
            key = f'{row["machine"]}/{row["section"]}'
            curves[key].append({"epoch": int(row["epoch"]), "train_loss": float(row["train_loss"]),
                                "validation_loss": float(row["validation_loss"])})
        for event in events:
            if event["phase"] == "epoch":
                curves[f'{event["machine"]}/{event["section"]}'].append(event)
            if event["phase"] == "evaluate":
                metrics.append({**event, "split": meta["split"], "score": ""})
    else:
        active = active_official(meta["epochs"]) if meta["protocol"] == "official" and meta["status"] == "running" else {}
        for mode, machine in legacy_machines():
            key = f"{mode}/{machine}"
            if meta["protocol"] == "joint":
                key = "joint/Dev + Eval"
            file = path / "logs/baseline" / legacy_name(mode, machine) / "log.csv"
            series = []
            for epoch, row in enumerate(read_csv(file), 1):
                if row.get("loss") and row.get("val_loss"):
                    loss, val = float(row["loss"]), float(row["val_loss"])
                    if isfinite(loss) and isfinite(val):
                        series.append({"epoch": epoch, "train_loss": loss, "validation_loss": val})
            if series:
                curves[key] = series
            if machine in active or series:
                stage = "score" if active.get(machine, {}).get("scoring") else "epoch"
                events.append({"phase": stage, "machine": machine, "split": mode,
                               "current": len(series), "total": meta["epochs"], "unit": "epoch"})
            if meta["protocol"] == "joint" and series:
                break
    saved = list(saved_metrics(meta, path))
    return {"run": meta, "curves": curves, "events": events[-48:], "metrics": saved or metrics,
            "has_predictions": (path / "predictions.csv").is_file(),
            "has_events": (path / "events.jsonl").is_file()}


def value(rows, metric):
    return harmonic_mean([row[key] for row in rows for key in (METRICS[:3] if metric == "omega" else (metric,))])


def estimate(values):
    return {"mean": mean(values) * 100, "std": stdev(values) * 100 if len(values) > 1 else None}


def paper_rows(items, dataset, split, metric):
    grouped = defaultdict(dict)
    for meta, path in items:
        if meta["dataset"] != dataset or meta["status"] != "complete":
            continue
        modes = defaultdict(list)
        for row in saved_metrics(meta, path):
            if row["split"] == split:
                modes[row["score"]].append(row)
        for score, rows in modes.items():
            name = f'{meta["experiment"]} / {score}' if score else meta["experiment"]
            group = (meta["protocol"], name)
            grouped[group].setdefault(meta["seed"] if meta["protocol"] == "section" else meta["key"], rows)
    tables = []
    for (protocol, name), trials in sorted(grouped.items(), key=lambda item: (
            ("official", "section", "legacy", "joint").index(item[0][0]), item[0][1])):
        cells = defaultdict(list)
        for rows in trials.values():
            by_machine = defaultdict(list)
            for row in rows:
                by_machine[row["machine"]].append(row)
            for machine, machine_rows in by_machine.items():
                cells[machine].append(value(machine_rows, metric))
        tables.append({"method": name, "protocol": protocol, "n": len(trials),
                       "machines": {key: estimate(values) for key, values in cells.items()},
                       "total": estimate([value(rows, metric) for rows in trials.values()])})
    machines = sorted({key for row in tables for key in row["machines"]}, key=str.casefold)
    return {"dataset": dataset, "split": split, "metric": metric, "machines": machines, "rows": tables}


def table_csv(table):
    columns = [*table["machines"], "Total"]
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["Method", "Training protocol", "Runs", "Metric",
                     *[f"{label} {stat} (%)" for label in columns for stat in ("mean", "sd")]])
    for row in table["rows"]:
        cells = {**row["machines"], "Total": row["total"]}
        writer.writerow([row["method"], row["protocol"], row["n"], METRIC_NAMES[table["metric"]],
                         *[(cells.get(col) or {}).get(stat) for col in columns for stat in ("mean", "std")]])
    return stream.getvalue()


def table_latex(table):
    columns = [*table["machines"], "Total"]
    newline = r" \\"
    title = (f'{METRIC_NAMES[table["metric"]]} on {table["dataset"].upper()} {table["split"]} (\\%). '
             r"Values are means with sample standard deviations where available. "
             r"${}^{\dagger}$ marks historical joint Dev and Eval training.")
    lines = ["% Requires booktabs from the AAAI Author Kit.", r"\begin{table*}[t]", r"\centering",
             r"\caption{" + title + "}", r"\small", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{lr" + "r" * len(columns) + "}", r"\toprule",
             "Method & Runs & " + " & ".join(columns) + newline, r"\midrule"]
    previous = None
    for row in table["rows"]:
        if previous is not None and previous != row["protocol"]:
            lines.append(r"\midrule")
        previous = row["protocol"]
        method = row["method"].replace(" (joint Dev/Eval)", "").replace("_", r"\_")
        if row["protocol"] == "joint":
            method += r"${}^{\dagger}$"
        cells = {**row["machines"], "Total": row["total"]}
        values = []
        for column in columns:
            cell = cells.get(column)
            if cell is None:
                values.append("--")
            elif cell["std"] is None:
                values.append(f'{cell["mean"]:.2f}')
            else:
                values.append(r"\shortstack[r]{" + f'{cell["mean"]:.2f}' + r"\\"
                              + f'$\\pm {cell["std"]:.2f}$' + "}")
        lines.append(" & ".join([method, str(row["n"]), *values]) + newline)
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
