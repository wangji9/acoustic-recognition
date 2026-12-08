"""Trace Dev ranking errors back to the original RDP4 frequency bands."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from acoustic_recognition.benchmark_data import sections
from acoustic_recognition.features import select_channels
from acoustic_recognition.models.reference_bank import fit, score_view, unit
from acoustic_recognition.validation import holdout
from audit_dcase_outputs import read_rows
from frequency_refinement_study import FREQUENCY
from report_six_directions import save
from six_direction_study import SEEDS, completed


def band_errors(features, state, config):
    return np.stack([score_view(unit(view), {key: value.numpy() for key, value in bank.items()}, config)
                     for view, bank in zip(features.transpose(1, 0, 2), state["banks"], strict=True)], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    subset = read_rows(args.report / "dev-bad-cases.csv")
    run_root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026/dev"
    reference = completed(run_root)[FREQUENCY]
    feature_root = Path(os.environ["ACOUSTIC_FEATURE_CACHE"]) / "dcase2026/dev"
    data = Path(os.environ["ACOUSTIC_DATA_ROOT"])
    output, summary = [], []
    for section in sections(data, "dcase2026", "dev"):
        cohorts = {}
        for label, domain in (("0", "source"), ("0", "target"), ("1", "source"), ("1", "target")):
            rows = [r for r in subset if r["machine"] == section.machine and r["label"] == label and r["domain"] == domain]
            metric = domain if label == "0" else "target"
            rows.sort(key=lambda r: float(r[f"d5_{metric}_ranking_error"]) - float(r[f"fusion_{metric}_ranking_error"]))
            for row in rows[:5]:
                cohorts[row["file"]] = row
        keys = [index for index, path in enumerate(section.test) if path.name in cohorts]
        all_bands = []
        for seed in SEEDS:
            config = json.loads((reference[seed][0] / "config.json").read_text())
            directory = feature_root / config["feature"]
            normal = select_channels(np.load(directory / f"{section.key}-train.npy"), config["channels"])
            clips = select_channels(np.load(directory / f"{section.key}-test.npy"), config["channels"])
            train, val = holdout(section.train, config["validation_fraction"], seed)
            domain = np.array([wav.name.split("_")[2] for wav in section.train])
            state, _ = fit(normal, train, domain, config)
            scores = band_errors(clips[keys], state, config)
            null = band_errors(normal[val], state, config)
            pct = (null[:, None] <= scores).mean(axis=0)
            all_bands.append(pct)
            for index, values in zip(keys, pct, strict=True):
                name = section.test[index].name
                case = cohorts[name]
                output.extend({"machine": section.machine, "file": name, "domain": case["domain"],
                               "label": case["label"], "seed": seed, "rdp4_band": band,
                               "normal_validation_percentile": value}
                              for band, value in enumerate(values, 1))
        matrix = np.stack(all_bands)
        means = matrix.mean(axis=0)
        for index, selected, all_seeds in zip(keys, means, matrix.transpose(1, 0, 2), strict=True):
            name = section.test[index].name
            case = cohorts[name]
            summary.append({"machine": section.machine, "file": name, "domain": case["domain"], "label": case["label"],
                            "target_rank_error_delta": case["target_rank_error_delta"],
                            "highest_rdp4_band": int(selected.argmax()) + 1,
                            "highest_mean_normal_percentile": float(selected.max()),
                            "bands_above_p95_all_seeds": int(np.sum((all_seeds > 0.95).all(axis=0)))})
    save(args.report / "dev-bad-case-bands.csv", output)
    save(args.report / "dev-bad-case-band-summary.csv", summary)
    print(f"Audited {len(summary)} clips and {len(output)} per-band responses.")


if __name__ == "__main__":
    main()
