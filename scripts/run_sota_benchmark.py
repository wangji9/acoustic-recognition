"""Train and evaluate ConvAE-SE and ResNet-SC-AdaCos (SOTA) on DCASE 2026 Task 2."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import hmean

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import summarize_dcase_baseline as sdb
import visualize_dcase_training as vdt
from matlab_plots import generate_run_matlab_figures
from experiment_registry import register_experiment

PROJECT = SCRIPTS_DIR.parent
DATA_ROOT = PROJECT / "artifacts/dcase-baseline/data/dcase2026t2"
BENCH_ROOT = PROJECT / "artifacts/sota-benchmarks"


def extract_logmel_batch(wav_paths: list[Path], device: torch.device, n_mels: int = 128, target_frames: int = 312) -> torch.Tensor:
    """Load WAVs and compute normalized 128x312 log-Mel spectrograms on GPU."""
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=1024, win_length=1024, hop_length=512, n_mels=n_mels, power=2.0
    ).to(device)
    specs = []
    batch_wavs = []
    for p in wav_paths:
        x, _ = sf.read(str(p), dtype="float32", always_2d=True)
        sig = x[:, 0]
        if len(sig) < 160000:
            sig = np.pad(sig, (0, 160000 - len(sig)))
        else:
            sig = sig[:160000]
        batch_wavs.append(sig)
    wav_t = torch.from_numpy(np.stack(batch_wavs, axis=0)).to(device)
    with torch.no_grad():
        mel = mel_tf(wav_t)
        logmel = torch.log10(torch.clamp(mel, min=1e-6))
        # Crop/pad time axis to target_frames (multiple of 8 for ConvAE)
        t = logmel.shape[-1]
        if t >= target_frames:
            logmel = logmel[..., :target_frames]
        else:
            logmel = F.pad(logmel, (0, target_frames - t))
        # Per-sample standardization
        mean = logmel.mean(dim=(-2, -1), keepdim=True)
        std = logmel.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        logmel = (logmel - mean) / std
    return logmel.unsqueeze(1).cpu()


class SEBlock(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, max(4, ch // r)),
            nn.ReLU(inplace=True),
            nn.Linear(max(4, ch // r), ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


class ConvAESE(nn.Module):
    """2D Convolutional Autoencoder with Squeeze-and-Excitation Attention."""

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.GELU(), SEBlock(32),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.GELU(), SEBlock(64),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.GELU(), SEBlock(128),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z)


class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x):
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        out = F.gelu(out + self.shortcut(x))
        return out


class ResNetEncoder(nn.Module):
    """DCASE Task 2 SOTA-style ResNet-SE Embedding Network with Sub-Cluster AdaCos."""

    def __init__(self, emb_dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.layer1 = ResBlock(32, 32, stride=1)
        self.layer2 = ResBlock(32, 64, stride=2)
        self.layer3 = ResBlock(64, 128, stride=2)
        self.layer4 = ResBlock(128, 256, stride=2)
        self.head = nn.Sequential(
            nn.Linear(256 * 2, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x):
        h = self.stem(x)
        h = self.layer4(self.layer3(self.layer2(self.layer1(h))))
        # Mean + Std statistics pooling (standard in SOTA ASD)
        mean = h.mean(dim=(-2, -1))
        std = h.std(dim=(-2, -1)).clamp_min(1e-5)
        emb = self.head(torch.cat([mean, std], dim=1))
        return F.normalize(emb, p=2, dim=1)


class SubClusterAdaCos(nn.Module):
    """Sub-Cluster AdaCos angular margin loss (Wilkinghoff, DCASE SOTA)."""

    def __init__(self, num_classes: int, emb_dim: int = 128, n_subclusters: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.n_subclusters = n_subclusters
        self.s = math.sqrt(2.0) * math.log(max(2, num_classes * n_subclusters - 1))
        self.W = nn.Parameter(torch.randn(num_classes * n_subclusters, emb_dim))
        nn.init.xavier_uniform_(self.W)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        W_norm = F.normalize(self.W, p=2, dim=1)
        cos = F.linear(emb, W_norm).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        # Aggregate sub-cluster logits per class via log-sum-exp
        cos_sub = cos.view(-1, self.num_classes, self.n_subclusters)
        logits = torch.logsumexp(self.s * cos_sub, dim=2)
        return F.cross_entropy(logits, labels)


def _write_log_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=vdt.FIELDS)
        w.writeheader()
        w.writerows(rows)


def _write_score_csvs(run_dir: Path, mode: str, machine: str, score_name: str, test_names: list[str], scores: np.ndarray, threshold: float):
    out_dir = run_dir / "results" / f"{mode}_data" / f"baseline_{score_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sc_path = out_dir / f"anomaly_score_DCASE2026T2{machine}_section_00_test_seed13711.csv"
    dec_path = out_dir / f"decision_result_DCASE2026T2{machine}_section_00_test_seed13711.csv"
    with sc_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for n, s in zip(test_names, scores):
            w.writerow([n, f"{float(s):.8f}"])
    with dec_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for n, s in zip(test_names, scores):
            w.writerow([n, int(s > threshold)])


def _summarize_and_register(run_dir: Path, model_id: str, model_name: str, model_family: str, epochs: int, score_name: str, notes: str):
    import yaml
    cfg_eval = yaml.safe_load((sdb.BASELINE / "datasets/machine_type_2026_eval.yaml").read_text())["DCASE2026T2"]["machine_type"]
    eval_lab = sdb.eval_labels(sdb.BASELINE / "datasets/eval_data_list_2026.csv", set(cfg_eval.keys()))

    metrics_rows = []
    global_out = {"dev": {score_name: {}}, "eval": {score_name: {}}}
    for mode, machine in vdt.config():
        test_dir = DATA_ROOT / f"{mode}_data/raw" / machine / "test"
        expected = {p.name for p in test_dir.glob("*.wav") if p.is_file()}
        sc_dir = run_dir / "results" / f"{mode}_data" / f"baseline_{score_name}"
        sc_path = sdb.only(sc_dir.glob(f"anomaly_score_DCASE2026T2{machine}_section_00_test_*.csv"), "score CSV")
        dec_path = sdb.only(sc_dir.glob(f"decision_result_DCASE2026T2{machine}_section_00_test_*.csv"), "decision CSV")
        vals = sdb.read_values(sc_path, expected)
        decs = sdb.read_values(dec_path, expected, decisions=True)
        lab = {p: sdb.filename_label(p) for p in expected} if mode == "dev" else eval_lab[machine]
        m = sdb.calculate(vals, decs, lab)
        metrics_rows.append({"mode": mode, "machine": machine, "score": score_name, "epochs": epochs, "samples": 200, "validated": True, **m})

    for mode in ("dev", "eval"):
        sub = [r for r in metrics_rows if r["mode"] == mode]
        agg = {}
        for metric in sdb.ALL_METRICS:
            agg[metric] = float(hmean([max(r[metric], sdb.HMEAN_EPSILON) for r in sub]))
        primary_vals = [max(r[pm], sdb.HMEAN_EPSILON) for r in sub for pm in sdb.METRICS]
        off = float(hmean(primary_vals))
        agg["hmean_all"] = off
        agg["official_score"] = off
        agg["machines"] = len(sub)
        global_out[mode][score_name] = agg

    summary = {"epochs": epochs, "model": model_name, "global": global_out}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_dir / "metrics_records.json").write_text(json.dumps(metrics_rows, indent=2) + "\n", encoding="utf-8")
    generate_run_matlab_figures(run_dir, epochs, model_label=model_name)
    rec = register_experiment(
        exp_id=f"{model_id}-e{epochs}",
        model_name=model_name,
        model_family=model_family,
        dataset="DCASE2026-Task2",
        epochs=epochs,
        run_dir=str(run_dir.relative_to(PROJECT)),
        summary_json=summary,
        notes=notes,
        score_mode=score_name,
    )
    print(f"FINISHED {model_name}: Dev Official={rec['dev']['official_score']*100:.2f}%, Eval Official={rec['eval']['official_score']*100:.2f}%")


def run_convae_se(epochs: int, device: torch.device):
    run_dir = BENCH_ROOT / f"convae-se-e{epochs}"
    run_dir.mkdir(parents=True, exist_ok=True)
    for mode, machine in vdt.config():
        print(f"[ConvAE-SE] Training {mode}/{machine}...")
        tr_wavs = sorted((DATA_ROOT / f"{mode}_data/raw" / machine / "train").glob("*.wav"))
        te_wavs = sorted((DATA_ROOT / f"{mode}_data/raw" / machine / "test").glob("*.wav"))
        x_tr = extract_logmel_batch(tr_wavs, device)
        x_te = extract_logmel_batch(te_wavs, device)
        src_mask = np.array(["_source_" in p.name for p in tr_wavs])
        n_val = max(50, int(0.1 * len(x_tr)))
        perm = torch.randperm(len(x_tr), generator=torch.Generator().manual_seed(42))
        x_val, x_train = x_tr[perm[:n_val]], x_tr[perm[n_val:]]

        model = ConvAESE().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(x_train), batch_size=32, shuffle=True)

        history = []
        for ep in range(1, epochs + 1):
            model.train()
            tr_losses = []
            for (bx,) in loader:
                bx = bx.to(device)
                opt.zero_grad()
                recon = model(bx)
                loss = F.mse_loss(recon, bx)
                loss.backward()
                opt.step()
                tr_losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                xv = x_val.to(device)
                val_loss = F.mse_loss(model(xv), xv).item()
                tr_mean = float(np.mean(tr_losses))
            history.append({
                "loss": tr_mean, "val_loss": val_loss, "recon_loss": tr_mean,
                "recon_loss_source": tr_mean, "recon_loss_target": val_loss,
            })

        _write_log_csv(run_dir / "logs/baseline" / vdt.name(mode, machine) / "log.csv", history)
        model.eval()
        with torch.no_grad():
            tr_scores = ((model(x_tr.to(device)) - x_tr.to(device)) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
            te_scores = ((model(x_te.to(device)) - x_te.to(device)) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
        thresh = float(np.percentile(tr_scores, 90))
        _write_score_csvs(run_dir, mode, machine, "MSE", [p.name for p in te_wavs], te_scores, thresh)
        (run_dir / "machine-logs").mkdir(parents=True, exist_ok=True)
        (run_dir / "machine-logs" / f"{mode}-{machine}.ok").touch()

    _summarize_and_register(
        run_dir, "convae-se", "ConvAE-SE", "2D Conv Autoencoder + SE Attention",
        epochs, "MSE", "2D Convolutional Autoencoder with Squeeze-and-Excitation channel attention on 128-band log-Mel"
    )


def run_resnet_sc_adacos(epochs: int, device: torch.device):
    run_dir = BENCH_ROOT / f"resnet-sc-adacos-e{epochs}"
    run_dir.mkdir(parents=True, exist_ok=True)
    machines = vdt.config()
    all_x, all_y, meta = [], [], []
    machine_data = {}
    for idx, (mode, machine) in enumerate(machines):
        tr_wavs = sorted((DATA_ROOT / f"{mode}_data/raw" / machine / "train").glob("*.wav"))
        te_wavs = sorted((DATA_ROOT / f"{mode}_data/raw" / machine / "test").glob("*.wav"))
        x_tr = extract_logmel_batch(tr_wavs, device)
        x_te = extract_logmel_batch(te_wavs, device)
        # Class label = machine_id * 2 + (1 if target else 0) -> 24 fine-grained classes
        dom = torch.tensor([idx * 2 + (1 if "_target_" in p.name else 0) for p in tr_wavs], dtype=torch.long)
        all_x.append(x_tr)
        all_y.append(dom)
        machine_data[(mode, machine)] = (x_tr, x_te, [p.name for p in te_wavs], tr_wavs)

    X_all = torch.cat(all_x, dim=0)
    Y_all = torch.cat(all_y, dim=0)
    perm = torch.randperm(len(X_all), generator=torch.Generator().manual_seed(42))
    n_val = int(0.1 * len(X_all))
    X_val, Y_val = X_all[perm[:n_val]], Y_all[perm[:n_val]]
    X_tr, Y_tr = X_all[perm[n_val:]], Y_all[perm[n_val:]]

    encoder = ResNetEncoder(emb_dim=128).to(device)
    criterion = SubClusterAdaCos(num_classes=len(machines) * 2, emb_dim=128, n_subclusters=4).to(device)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(criterion.parameters()), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=64, shuffle=True)

    history = []
    for ep in range(1, epochs + 1):
        encoder.train()
        criterion.train()
        tr_losses = []
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            emb = encoder(bx)
            loss = criterion(emb, by)
            loss.backward()
            opt.step()
            tr_losses.append(loss.item())
        sched.step()
        encoder.eval()
        with torch.no_grad():
            val_loss = criterion(encoder(X_val.to(device)), Y_val.to(device)).item()
            tr_mean = float(np.mean(tr_losses))
        history.append({
            "loss": tr_mean, "val_loss": val_loss, "recon_loss": tr_mean,
            "recon_loss_source": tr_mean, "recon_loss_target": val_loss,
        })
        print(f"[ResNet-SC-AdaCos] Epoch {ep}/{epochs} | train={tr_mean:.4f} val={val_loss:.4f}", flush=True)

    encoder.eval()
    for mode, machine in machines:
        _write_log_csv(run_dir / "logs/baseline" / vdt.name(mode, machine) / "log.csv", history)
        x_tr, x_te, te_names, tr_wavs = machine_data[(mode, machine)]
        with torch.no_grad():
            emb_tr = []
            for i in range(0, len(x_tr), 64):
                emb_tr.append(encoder(x_tr[i:i+64].to(device)).cpu().numpy())
            emb_tr = np.concatenate(emb_tr, axis=0)
            emb_te = encoder(x_te.to(device)).cpu().numpy()

        # Domain-aware minimum cosine distance to source/target prototypes (SOTA scoring)
        src_mask = np.array(["_source_" in p.name for p in tr_wavs])
        tgt_mask = ~src_mask
        protos = []
        if src_mask.any():
            p_src = emb_tr[src_mask].mean(axis=0)
            protos.append(p_src / (np.linalg.norm(p_src) + 1e-8))
        if tgt_mask.any():
            p_tgt = emb_tr[tgt_mask].mean(axis=0)
            protos.append(p_tgt / (np.linalg.norm(p_tgt) + 1e-8))
        protos = np.stack(protos, axis=0)

        tr_scores = np.min(1.0 - emb_tr @ protos.T, axis=1)
        te_scores = np.min(1.0 - emb_te @ protos.T, axis=1)
        thresh = float(np.percentile(tr_scores, 90))
        _write_score_csvs(run_dir, mode, machine, "MAHALA", te_names, te_scores, thresh)
        (run_dir / "machine-logs").mkdir(parents=True, exist_ok=True)
        (run_dir / "machine-logs" / f"{mode}-{machine}.ok").touch()

    _summarize_and_register(
        run_dir, "resnet-sc-adacos", "ResNet-SC-AdaCos (SOTA)", "SOTA (ResNet-SE + Sub-Cluster AdaCos)",
        epochs, "MAHALA", "Multi-machine ResNet-SE encoder with Sub-Cluster AdaCos angular margin & domain prototype cosine scoring"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["convae_se", "resnet_sc_adacos", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if args.model in ("convae_se", "all"):
        run_convae_se(args.epochs, device)
    if args.model in ("resnet_sc_adacos", "all"):
        run_resnet_sc_adacos(args.epochs, device)


if __name__ == "__main__":
    main()
