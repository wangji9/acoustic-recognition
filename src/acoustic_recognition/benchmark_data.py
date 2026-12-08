"""Read the released Task 2 file lists without moving WAVs."""

import csv
from dataclasses import dataclass
from pathlib import Path


MACHINES = {
    "dcase2026": {
        "dev": ("ToyCar", "ToyCarEmu", "bearingEmu", "fan", "gearboxEmu", "sliderEmu", "valveEmu"),
        "eval": ("BlowerDustCollector", "Sander", "SewingMachine", "ToothBrush", "ToyDrone"),
    },
    "dcase2025": {
        "dev": ("ToyCar", "ToyTrain", "bearing", "fan", "gearbox", "slider", "valve"),
        "eval": ("AutoTrash", "BandSealer", "CoffeeGrinder", "HomeCamera", "Polisher",
                 "ScrewFeeder", "ToyPet", "ToyRCCar"),
    },
    "mimii_due": {"dev": ("fan", "gearbox", "pump", "slider", "valve")},
}
DIRECTORIES = {
    "dcase2026": "DCASE2026-Task2",
    "dcase2025": "DCASE2025-Task2",
    "mimii_due": "MIMII-DUE",
}


@dataclass(frozen=True)
class Section:
    machine: str
    number: str
    train: list[Path]
    test: list[Path]

    @property
    def key(self):
        return f"{self.machine}-{self.number}"


def sections(data_root, dataset, split):
    audio = data_root / DIRECTORIES[dataset] / "audio"
    for machine in MACHINES[dataset][split]:
        if dataset == "mimii_due":
            directory = audio / f"dev_data_{machine}" / machine
            for number in ("00", "01", "02"):
                pattern = f"section_{number}_*.wav"
                test = sorted(directory.glob(f"*_test/{pattern}"))
                yield Section(machine, number, sorted(directory.glob(f"train/{pattern}")), test)
            continue

        if split == "dev":
            archive = "dev_ToyCar_r2" if (dataset, machine) == ("dcase2026", "ToyCar") else f"dev_{machine}"
            train_dir = test_dir = audio / "dev" / archive / machine
        else:
            train_dir = audio / "additional_train" / f"eval_data_{machine}_train" / machine
            test_dir = audio / "eval" / f"eval_data_{machine}_test" / machine
        yield Section(machine, "00", sorted(train_dir.glob("train/*.wav")),
                      sorted(test_dir.glob("test/*.wav")))


def labels_from_names(dataset, split, project):
    if split == "dev":
        return {}
    year = dataset.removeprefix("dcase")
    mapping = project / f"reference-repos/dcase-official-baseline/datasets/eval_data_list_{year}.csv"
    labels = {}
    with mapping.open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if len(row) == 1:
                machine = row[0].strip()
            elif row:
                labels[machine, row[0]] = filename_label(row[1])
    return labels


def filename_label(name):
    _, _, domain, _, label, *_ = Path(name).stem.split("_")
    return domain, int(label == "anomaly")
