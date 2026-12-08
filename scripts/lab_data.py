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


def gpu_history(directory, start=None, end=None):
    if start:
        files = sorted(directory.glob("*.jsonl"))
        return [row for file in files if start[:10] <= file.stem <= end[:10]
                for row in jsonl(file) if start[:19] <= row["time"][:19] <= end[:19]]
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
        method, _, tag = path.name.rpartition("-e")
        epochs = tag.partition("-")[0]
        if method not in LEGACY_METHODS or not epochs.isdigit():
            continue
        complete = (path / "summary.json").is_file()
        recorded = read_json(path / "live-run.json", {})
        status = recorded.get("status")
        if status == "running" and not Path(f'/proc/{recorded["pid"]}').is_dir():
            status = "interrupted"
        current = active_legacy == int(epochs) and not complete
        note = ("Historical joint training used normal clips from both Dev and Eval machine types. "
                "Scoring used cosine prototypes.") if method.startswith("resnet") else "Historical per-machine ConvAE-SE."
        yield {"key": f"legacy/{path.name}", "experiment": LEGACY_METHODS[method], "dataset": "dcase2026",
               "split": "joint" if method.startswith("resnet") else "dev / eval",
               "epochs": int(epochs), "seed": None, "status": status or ("running" if current else
               "complete" if complete else "partial"), "note": note, "error": recorded.get("error"),
               "progress": read_json(path / "progress.json"),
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
    events = jsonl(path / "events.jsonl")
    actual_events = bool(events)
    if meta["protocol"] == "section" or actual_events:
        old_history = read_csv(path / "history.csv") if not events else ()
        for row in old_history:
            key = f'{row["machine"]}/{row["section"]}'
            curves[key].append({"epoch": int(row["epoch"]), "train_loss": float(row["train_loss"]),
                                "validation_loss": float(row["validation_loss"])})
        for event in events:
            if event["phase"] == "epoch":
                prefix = f'{event["split"]}/' if event.get("split") and meta["protocol"] == "legacy" else ""
                curves[f'{prefix}{event["machine"]}/{event["section"]}'].append(event)
            if event["phase"] == "evaluate" and all(key in event for key in METRICS[:3]):
                metrics.append({"split": meta["split"], "score": "", **event})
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
            "time_window": [events[0]["time"], events[-1]["time"]] if actual_events else [],
            "has_predictions": (path / "predictions.csv").is_file(),
            "has_events": (path / "events.jsonl").is_file()}


def distribution(path, machine=None):
    rows = [row for row in read_csv(path / "predictions.csv")]
    if not rows:
        return {"machines": [], "bins": []}
    machines = sorted({row["machine"] for row in rows})
    machine = machine if machine in machines else machines[0]
    scores = [(float(row["score"]), int(row["label"])) for row in rows if row["machine"] == machine]
    low, high = min(score for score, _ in scores), max(score for score, _ in scores)
    width = (high - low or 1) / 20
    bins = [{"left": low + i * width, "normal": 0, "anomaly": 0} for i in range(20)]
    for score, label in scores:
        bins[min(19, int((score - low) / width))]["anomaly" if label else "normal"] += 1
    return {"machine": machine, "machines": machines, "bins": bins}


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
    metric_name = r"$\Omega$" if table["metric"] == "omega" else METRIC_NAMES[table["metric"]]
    title = (f'{metric_name} on {table["dataset"].upper()} {table["split"]} (\\%). '
             r"Values are means with sample standard deviations where available. "
             r"${}^{\dagger}$ marks historical joint Dev and Eval training.")
    lines = ["% Requires booktabs from the AAAI Author Kit.", r"\begin{table*}[t]", r"\centering",
             r"\caption{" + title + "}", r"\small", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{lr" + "r" * len(columns) + "}", r"\toprule",
             "Method & Runs & " + " & ".join(columns) + newline, r"\midrule"]
    previous = None
    best = {}
    for candidate in (row for row in table["rows"] if row["protocol"] == "section"):
        for column, cell in {**candidate["machines"], "Total": candidate["total"]}.items():
            best[column] = max(best.get(column, 0), cell["mean"])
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
            else:
                estimate_text = f'{cell["mean"]:.2f}'
                if row["protocol"] == "section" and cell["mean"] == best[column]:
                    estimate_text = r"\textbf{" + estimate_text + "}"
                values.append(estimate_text if cell["std"] is None else
                              r"\shortstack[r]{" + estimate_text + r"\\"
                              + f'$\\pm {cell["std"]:.2f}$' + "}")
        lines.append(" & ".join([method, str(row["n"]), *values]) + newline)
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


def domain_latex(meta, rows):
    method = meta["experiment"].replace("_", r"\_")
    caption = f"Per-machine scores for {method} (\\%)."
    if meta["protocol"] == "joint":
        caption += " Historical joint training on normal data from Dev and Eval machine types."
    newline = r" \\"
    lines = ["% Requires booktabs from the AAAI Author Kit.", r"\begin{table*}[t]", r"\centering",
             r"\caption{" + caption + "}", r"\small", r"\begin{tabular}{lllrrr}", r"\toprule",
             r"Machine & Split & Scoring & \multicolumn{2}{c}{AUC} & pAUC" + newline,
             r"\cmidrule(lr){4-5}", " & & & Source & Target & @ 0.1" + newline, r"\midrule"]
    for row in rows:
        values = [f'{row["machine"]} / {row["section"]}', row["split"], row.get("score") or "--",
                  *[f'{100 * row[key]:.2f}' for key in METRICS[:3]]]
        lines.append(" & ".join(values) + newline)
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
