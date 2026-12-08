"""Check real DCASE runs against their WAV manifests and official labels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import hmean
import soundfile as sf
from sklearn.metrics import roc_auc_score

from acoustic_recognition.benchmark_data import filename_label, labels_from_names, sections
from acoustic_recognition.features import select_channels


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(run, benchmark, official, data_root, features_root):
    config = json.loads((run / "config.json").read_text())
    files = read_rows(run / "predictions.csv")
    fusion = config["model"] == "fusion"
    membership = [] if fusion else read_rows(run / "split_manifest.csv")
    validation_file = run / "validation_scores.csv"
    if validation_file.is_file():
        normal_scores = read_rows(validation_file)
        expected_validation = {(row["machine"], row["section"], Path(row["file"]).name)
                               for row in membership if row["role"] == "validation"}
        assert len(normal_scores) == len(expected_validation), run
        assert {(row["machine"], row["section"], row["file"]) for row in normal_scores} == expected_validation, run
        assert np.isfinite([float(row["score"]) for row in normal_scores]).all(), run
    if fusion:
        identity = ("machine", "section", "file", "domain", "label")
        items = {tuple(row[key] for key in identity) for row in files}
        for member in config["members"]:
            rows = read_rows(run.with_name(member) / "predictions.csv")
            assert len(rows) == len(files) and {tuple(row[key] for key in identity) for row in rows} == items, run
    else:
        cache = features_root / config["dataset"] / config["split"] / config["feature"]
    all_metrics = []
    layouts = set()
    for section in benchmark:
        section_id = (section.machine, section.number)
        test_rows = [row for row in files if (row["machine"], row["section"]) == section_id]
        members = [row for row in membership if (row["machine"], row["section"]) == section_id]
        if not fusion:
            expected = {path.relative_to(data_root).as_posix() for path in section.train}
            assert len(members) == len(expected) and {row["file"] for row in members} == expected, (run, section_id)
            assert {row["role"] for row in members} == {"train", "validation"}, (run, section_id)
        assert [row["file"] for row in test_rows] == [path.name for path in section.test], (run, section_id)
        expected_classes = [official[section.machine, path.name] if config["split"] == "eval"
                            else filename_label(path.name) for path in section.test]
        assert expected_classes == [(row["domain"], int(row["label"])) for row in test_rows], (run, section_id)
        scores = np.array([float(row["score"]) for row in test_rows])
        assert np.isfinite(scores).all(), (run, section_id)
        domain, label = np.array([row[0] for row in expected_classes]), np.array([row[1] for row in expected_classes])
        for domain_name in ("source", "target"):
            select = (domain == domain_name) | (label == 1)
            all_metrics.append(roc_auc_score(label[select], scores[select]))
        all_metrics.append(roc_auc_score(label, scores, max_fpr=0.1))
        if not fusion:
            for kind, paths in (("train", section.train), ("test", section.test)):
                raw = np.load(cache / f"{section.key}-{kind}.npy", mmap_mode="r")
                selected = select_channels(raw[:1], config["channels"])
                assert raw.shape[0] == len(paths), (run, section_id, kind)
                layouts.add((raw.shape[1:], selected.shape[1:]))
    assert len(files) == sum(len(section.test) for section in benchmark), run
    actual = float(hmean(all_metrics))
    published = json.loads((run / "summary.json").read_text())["omega"]
    assert abs(actual - published) < 1e-10, (run, actual, published)
    return {"split": config["split"], "run": run.name, "method": config["experiment"],
            "seed": config["seed"], "frontend": config.get("feature", "fusion"), "channel_view": config.get("channels", ""),
            "cached_and_model_input_shapes": repr(sorted(layouts)), "test_clips": len(files),
            "omega_recomputed": actual}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    bench = {}
    results = []
    for run in args.runs:
        split = run.parent.name
        if split not in bench:
            units = list(sections(args.data, "dcase2026", split))
            formats = set()
            for section in units:
                for path in (*section.train, *section.test):
                    info = sf.info(path)
                    assert info.channels == 2, path
                    formats.add((info.samplerate, info.channels))
            print(f"{split}: WAV sample rates and channel counts {sorted(formats)}")
            bench[split] = (units, labels_from_names("dcase2026", split, Path.cwd()))
        results.append(audit(run, *bench[split], args.data, args.features))
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Matched the original WAVs, partitions, feature layouts and scores for {len(results)} runs.")


if __name__ == "__main__":
    main()
