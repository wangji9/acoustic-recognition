"""Live Dev comparisons from immutable, completed experiment outputs."""

from collections import defaultdict
from functools import lru_cache
from statistics import harmonic_mean, mean

import numpy as np

from lab_data import normal_reference_scores, read_csv, read_json


PREVIOUS = ["P1-BEATs-DualFuture-Base", "P2-BEATs-HistoryDiffusion-DDIM8", "P3-CLAP-TextNormal-Calibrated",
            "P4-BEATs-UtilityPolicy-Queries4", "P5-BEATs-NoiseIntervention-Inv3",
            "NA-BEATs-DomainContrastive-FrequencyKNN-Common35-equal",
            "NA-BEATs-DomainContrastive-FrequencyKNN"]
SEEDS = (42, 13711, 2026)
METRICS = ("auc_source", "auc_target", "pauc", "omega")


@lru_cache(maxsize=512)
def results(path):
    cells = {}
    for row in read_csv(path / "metrics.csv"):
        values = {k: 100 * float(row[k]) for k in METRICS[:3]}
        values["omega"] = harmonic_mean(values.values())
        cells[row["machine"]] = values
    summary = read_json(path / "summary.json")
    return cells, {k: 100 * summary[k] for k in METRICS}


@lru_cache(maxsize=512)
def failures(path):
    validation, examples, groups = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(list))
    for row in normal_reference_scores(path):
        validation[row["machine"]].append(float(row["score"]))
    thresholds = {m: float(np.quantile(x, .95)) for m, x in validation.items()}
    for row in read_csv(path / "predictions.csv"):
        m, score = row["machine"], float(row["score"])
        if m in thresholds:
            label = int(row["label"])
            groups[m][row["domain"] + str(label)].append(score)
            margin = score - thresholds[m]
            if (margin > 0) != bool(label):
                examples[m].append(dict(file=row["file"], domain=row["domain"], label=label, score=score,
                                        threshold=thresholds[m], margin=margin))
    cases = {m: [max(group, key=lambda r: abs(r["margin"])) for label in (0, 1)
                if (group := [r for r in rows if r["label"] == label])] for m, rows in examples.items()}
    distribution = {m: dict(threshold=thresholds[m], groups={k: np.quantile(v, [.05,.25,.5,.75,.95]).tolist()
                                                              for k,v in subsets.items()})
                    for m, subsets in groups.items()}
    return cases, distribution


def snapshot(root, report):
    names = set(PREVIOUS) | {f.stem for f in (report / "configs").glob("*.toml")}
    paths = defaultdict(dict)
    for path in sorted(root.glob("*")):
        parts = path.name.split("_", 1)
        if len(parts) != 2:
            continue
        method, _, seed = parts[1].rpartition("_s")
        if method not in names or seed not in {"42", "13711", "2026"}:
            continue
        info = read_json(path / "run.json", {})
        if info.get("status") == "complete":
            paths[method][int(seed)] = path
    rows = []
    for name, trials in paths.items():
        seeds = [s for s in SEEDS if s in trials]
        entries = [results(trials[s]) for s in seeds]
        cells = {m: {k: mean(entry[0][m][k] for entry in entries) for k in METRICS} for m in entries[0][0]}
        cases, distributions = failures(trials[seeds[0]])
        rows.append(dict(method=name, family=name.split("-")[0], previous=name in PREVIOUS, seeds=seeds,
                         total={k: mean(entry[1][k] for entry in entries) for k in METRICS}, cells=cells,
                         examples=cases, distributions=distributions, example_seed=seeds[0], run=trials[seeds[0]].name))
    return dict(rows=rows, notes=read_json(report / "iteration-notes.json", []))
