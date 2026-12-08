"""Read live and archived acoustic runs and export paper tables."""

from collections import defaultdict, deque
import csv
from datetime import datetime, timezone
from functools import lru_cache
import io
import json
from math import isfinite
from pathlib import Path
from statistics import harmonic_mean, mean, stdev
from zoneinfo import ZoneInfo


METRICS = ("auc_source", "auc_target", "pauc", "omega")
METRIC_NAMES = {"auc_source": "Source AUC", "auc_target": "Target AUC", "pauc": "pAUC", "omega": "Omega"}
LEGACY_METHODS = {
    "convae-se": "ConvAE-SE (historical)",
    "resnet-sc-adacos": "ResNet-SC-AdaCos (joint Dev/Eval)",
}
PARADIGM_TEX = {
    "预测式自监督": "Predictive SSL",
    "历史条件扩散": "Conditional DDPM",
    "音频语言语义": "Audio language",
    "主动声学感知": "Active sensing",
    "环境干预与因果解耦": "Intervention",
    "多尺度与分数融合": "Score fusion",
    "扩散建模": "Diffusion",
    "自回归预测": "Causal AR",
    "双通道与噪声感知": "Paired audio",
    "自监督与域适配": "Self-supervised",
    "无监督分布与状态建模": "State / density",
    "原型、局部密度与记忆库": "Local memory",
    "自编码与重构": "Autoencoder",
    "历史监督与合训": "Historical",
    "冻结预训练表征": "Frozen features",
}


def read_json(path, fallback=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else fallback


def read_csv(path):
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as stream:
            yield from csv.DictReader(stream)


def normal_reference_scores(path):
    archive=path/"validation_scores.csv"
    if archive.is_file():
        return list(read_csv(archive))
    config=read_json(path/"config.json",{})
    if config.get("model")!="fusion" or config.get("method") not in ("equal","relative_spread"):
        return []
    if config.get("normalization") not in ("p95","iqr","zscore"):
        return []
    grouped=defaultdict(list)
    members={}
    for branch in read_csv(path/"calibration.csv"):
        member=branch["member"]
        if member not in members:
            rows=read_csv(path.parent/member/"validation_scores.csv")
            pool=defaultdict(dict)
            for row in rows:
                pool[row["machine"],row["section"]][row["file"]]=float(row["score"])
            members[member]=pool
        section=branch["machine"],branch["section"]
        weight,center,scale=(float(branch[k]) for k in ("weight","center","scale"))
        grouped[section].append({key:weight*(value-center)/scale for key,value in members[member][section].items()})
    scores=[]
    for (machine,section),branches in grouped.items():
        if all(b.keys()==branches[0].keys() for b in branches[1:]):
            scores.extend(dict(machine=machine,section=section,file=name,domain=name.split("_")[2],
                               score=sum(b[name] for b in branches)) for name in branches[0])
    return scores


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
    training = {}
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
            if event["phase"] == "fitted" and event.get("trained_epochs"):
                key = f'{event["machine"]}/{event["section"]}'
                training[key] = {name: event[name] for name in ("trained_epochs", "selected_epoch", "stop_reason")}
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
    return {"run": meta, "curves": curves, "training": training, "events": events[-48:], "metrics": saved or metrics,
            "time_window": [events[0]["time"], events[-1]["time"]] if actual_events else [],
            "has_predictions": (path / "predictions.csv").is_file(),
            "has_validation_scores": (path / "validation_scores.csv").is_file(),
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


@lru_cache(maxsize=2048)
def event_runtime(path, modified):
    start = None
    spans = []
    for event in jsonl(path):
        if event["phase"] == "started":
            start = datetime.fromisoformat(event["time"])
        elif event["phase"] in ("complete", "trained") and start is not None:
            spans.append((datetime.fromisoformat(event["time"]) - start).total_seconds())
            start = None
        elif event["phase"] == "failed":
            start = None
    return sum(spans) if spans else None


def runtime_seconds(meta, path):
    # Legacy joint runs cover both splits and have no comparable per-split timer.
    if meta["protocol"] != "section":
        return None
    events = path / "events.jsonl"
    if events.is_file():
        seconds = event_runtime(events, events.stat().st_mtime_ns)
    else:
        # Earlier runners created the UTC run ID and config together and wrote the
        # summary at completion. Skip copied files whose original time was lost.
        config, summary = path / "config.json", path / "summary.json"
        if not config.is_file() or not summary.is_file():
            return None
        start = datetime.strptime(path.name.split("_", 1)[0], "%Y%m%dT%H%M%S%fZ")
        start = start.replace(tzinfo=timezone.utc).timestamp()
        end = summary.stat().st_mtime
        seconds = end - start if end >= start and abs(config.stat().st_mtime - start) <= 2 else None
    if seconds is None:
        return None
    if meta.get("model") == "fusion":
        for member in meta["members"]:
            directory = path.with_name(member)
            info = read_json(directory / "run.json")
            elapsed = runtime_seconds({**info, "protocol": "section"}, directory) if info else None
            if elapsed is None:
                return None
            seconds += elapsed
    return seconds


def start_time(meta, path):
    if meta["protocol"] == "section":
        stamp = path.name.split("_", 1)[0]
        return datetime.strptime(stamp, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc)
    if not (path / "live-run.json").is_file():
        return None
    for event in jsonl(path / "events.jsonl"):
        if event["phase"] == "started":
            return datetime.fromisoformat(event["time"])
    return None


def technology_paradigm(meta):
    name = meta["experiment"].casefold()
    model = meta.get("model")
    categories = {"state_predictive": "预测式自监督", "conditional_diffusion": "历史条件扩散",
                  "semantic_state": "音频语言语义", "active_acoustic": "主动声学感知",
                  "causal_disentangle": "环境干预与因果解耦", "operating_state": "无监督分布与状态建模",
                  "transition_ar": "预测式自监督", "transition_diffusion": "历史条件扩散",
                  "semantic_experts": "音频语言语义", "sequential_bands": "主动声学感知",
                  "intervention_metric": "环境干预与因果解耦", "patch_future": "预测式自监督",
                  "patch_diffusion": "历史条件扩散", "patch_language": "音频语言语义",
                  "patch_acquisition": "主动声学感知", "patch_intervention": "环境干预与因果解耦",
                  "patch_reference": "自监督与域适配", "flow_diffusion": "历史条件扩散",
                  "conditional_tube":"环境干预与因果解耦"}
    if model == "crisp_ad":
        return next((label for marker,label in (("-p1-","预测式自监督"),("-p3-","音频语言语义"),
                    ("-p4-","主动声学感知"),("-p5-","环境干预与因果解耦")) if marker in "-"+name),
                    "无监督分布与状态建模")
    if model in categories:
        return categories[model]
    if model == "fusion":
        return "多尺度与分数融合"
    if model == "token_diffusion" or "diffusion" in name:
        return "扩散建模"
    if model == "causal_tokens" or "causal" in name:
        return "自回归预测"
    if name.startswith(("e4-", "e5-", "d2-", "noise-reference")) or name.startswith("merl-"):
        return "双通道与噪声感知"
    if model in ("masked_band", "temporal_tokens", "temporal_corruption", "normal_adapter") or "adapter" in name:
        return "自监督与域适配"
    if model in ("gaussian", "gmm", "subspace", "switching_tokens", "recording_density") or name.startswith(("e1-", "d3-")):
        return "无监督分布与状态建模"
    if name.startswith(("e6-", "d4-")) or model in ("local_knn", "domain_knn", "temporal_bank") or "prototype" in name:
        return "原型、局部密度与记忆库"
    if model in ("dense_ae", "temporal_ae") or meta["protocol"] == "official" or name.startswith("convae"):
        return "自编码与重构"
    if meta["protocol"] in ("joint", "legacy"):
        return "历史监督与合训"
    return "冻结预训练表征"


def paper_rows(items, dataset, split, metric):
    grouped = defaultdict(dict)
    first_attempts = {}
    for meta, path in items:
        if meta["dataset"] != dataset:
            continue
        started = start_time(meta, path)
        if meta["protocol"] == "section" and meta["split"] == split and started is not None:
            name = meta["experiment"]
            first_attempts[name] = min(first_attempts.get(name, started), started)
        if meta["status"] != "complete":
            continue
        modes = defaultdict(list)
        for row in saved_metrics(meta, path):
            if row["split"] == split:
                modes[row["score"]].append(row)
        for score, rows in modes.items():
            name = f'{meta["experiment"]} / {score}' if score else meta["experiment"]
            group = (meta["protocol"], name)
            trial = meta["seed"] if meta["protocol"] == "section" else meta["key"]
            if trial not in grouped[group]:
                grouped[group][trial] = (rows, runtime_seconds(meta, path), started, technology_paradigm(meta))
    tables = []
    for (protocol, name), trials in sorted(grouped.items(), key=lambda item: (
            ("official", "section", "legacy", "joint").index(item[0][0]), item[0][1])):
        cells = defaultdict(list)
        for rows, _, _, _ in trials.values():
            by_machine = defaultdict(list)
            for row in rows:
                by_machine[row["machine"]].append(row)
            for machine, machine_rows in by_machine.items():
                cells[machine].append(value(machine_rows, metric))
        times = [elapsed for _, elapsed, _, _ in trials.values() if elapsed is not None]
        first = first_attempts.get(name) if protocol == "section" else min(
            (started for _, _, started, _ in trials.values() if started is not None), default=None)
        duration = {"n": len(times), "mean": mean(times),
                    "std": stdev(times) if len(times) > 1 else None} if times else None
        tables.append({"method": name, "protocol": protocol, "n": len(trials),
                       "paradigm": next(iter(trials.values()))[3],
                       "machines": {key: estimate(values) for key, values in cells.items()},
                       "total": estimate([value(rows, metric) for rows, _, _, _ in trials.values()]),
                       "runtime_seconds": duration,
                       "started_at": first.astimezone(ZoneInfo("Asia/Shanghai")).isoformat(timespec="microseconds") if first else None})
    tables.sort(key=lambda row: (row["started_at"] is None, row["started_at"] or ""))
    machines = sorted({key for row in tables for key in row["machines"]}, key=str.casefold)
    return {"dataset": dataset, "split": split, "metric": metric, "machines": machines, "rows": tables}


def table_csv(table):
    columns = [*table["machines"], "Total"]
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["Method", "Paradigm", "Training protocol", "Runs", "Metric",
                     *[f"{label} {stat} (%)" for label in columns for stat in ("mean", "sd")],
                     "Runtime mean (s)", "Runtime sd (s)", "Timed runs", "First start (UTC+08:00)"])
    for row in table["rows"]:
        cells = {**row["machines"], "Total": row["total"]}
        duration = row["runtime_seconds"] or {}
        writer.writerow([row["method"], row["paradigm"], row["protocol"], row["n"], METRIC_NAMES[table["metric"]],
                         *[(cells.get(col) or {}).get(stat) for col in columns for stat in ("mean", "std")],
                         duration.get("mean"), duration.get("std"), duration.get("n", 0), row["started_at"]])
    return stream.getvalue()


def latex_machine(label):
    if label.endswith("Emu"):
        return r"\shortstack[r]{" + label[:-3] + r"\\Emu}"
    # Longer CamelCase names fit as two lines while retaining the benchmark label.
    for index, char in enumerate(label[3:], 3):
        if len(label) > 10 and char.isupper():
            return r"\shortstack[r]{" + label[:index] + r"\\" + label[index:] + "}"
    return label


def table_latex(table):
    columns = [*table["machines"], "Total"]
    newline = r" \\"
    metric_name = r"$\Omega$" if table["metric"] == "omega" else METRIC_NAMES[table["metric"]]
    title = (f'{metric_name} on {table["dataset"].upper()} {table["split"]} (\\%). '
             r"Values are means with sample standard deviations where available. "
             r"Time is the mean wall-clock duration in seconds for one run. "
             r"Fusion times sum all member runs and the fusion pass. "
             r"Start is the first recorded attempt in UTC+8. "
             r"${}^{\dagger}$ marks historical joint Dev and Eval training.")
    lines = ["% Requires booktabs from the AAAI Author Kit."]
    header = [r"\small", r"\setlength{\tabcolsep}{1.2pt}",
              r"\begin{tabular}{@{}p{.75in}p{1.28in}r" + "r" * (len(columns) + 2) + "@{}}", r"\toprule",
              "Paradigm & Method & Runs & " + " & ".join([*(latex_machine(column) for column in columns),
                                               "Time (s)", "First start"]) + newline, r"\midrule"]
    footer = [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    best = {}
    for candidate in (row for row in table["rows"] if row["protocol"] == "section"):
        for column, cell in {**candidate["machines"], "Total": candidate["total"]}.items():
            best[column] = max(best.get(column, 0), cell["mean"])
    groups = defaultdict(list)
    for row in table["rows"]:
        groups[row["paradigm"]].append(row)
    previous = None
    for index, row in enumerate(row for group in groups.values() for row in group):
        if index % 18 == 0:
            if index:
                lines.extend(footer)
            caption = title if not index else title + " Continued."
            lines.extend([r"\begin{table*}[t]", r"\centering", r"\caption{" + caption + "}", *header])
            previous = None
        paradigm = row["paradigm"]
        if previous is not None and previous != paradigm:
            lines.append(r"\midrule")
        category = PARADIGM_TEX.get(paradigm, "Other") if previous != paradigm else ""
        previous = paradigm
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
        duration = row["runtime_seconds"]
        run_time = f'{duration["mean"]:.1f}' if duration else "--"
        started = row["started_at"]
        start_cell = r"\shortstack[r]{" + started[:10] + r"\\" + started[11:19] + "}" if started else "--"
        method = r"{\raggedright " + method + r"\par}"
        lines.append(" & ".join([category, method, str(row["n"]), *values, run_time, start_cell]) + newline)
    return "\n".join([*lines, *footer] if table["rows"] else lines)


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
