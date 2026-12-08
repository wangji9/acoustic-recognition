"""Re-run the historical ConvAE-SE and joint-machine ResNet comparison."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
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
sys.path.insert(0, str(PROJECT / "src"))

from acoustic_recognition.models.legacy import ConvAESE, ResNetEncoder, SubClusterAdaCos
from acoustic_recognition.progress import Progress, write_json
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


def _summarize_and_register(run_dir: Path, model_name: str, model_family: str, epochs: int,
                            score_name: str, notes: str, progress):
    import yaml
    cfg_eval = yaml.safe_load((sdb.BASELINE / "datasets/machine_type_2026_eval.yaml").read_text())["DCASE2026T2"]["machine_type"]
    eval_lab = sdb.eval_labels(sdb.BASELINE / "datasets/eval_data_list_2026.csv", set(cfg_eval.keys()))

    metrics_rows = []
    global_out = {"dev": {score_name: {}}, "eval": {score_name: {}}}
    machines = vdt.config()
    for index, (mode, machine) in enumerate(machines, 1):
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
        progress.emit("evaluate", machine=machine, section="00", split=mode,
                      score="cosine" if model_name.startswith("ResNet") else score_name,
                      auc_source=m["AUCsource"], auc_target=m["AUCtarget"], pauc=m["pAUC"],
                      current=index, total=len(machines), unit="section")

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
        exp_id=run_dir.name,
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


def run_convae_se(epochs: int, device: torch.device, run_dir, progress):
    machines = vdt.config()
    for index, (mode, machine) in enumerate(machines, 1):
        scope = {"machine": machine, "split": mode, "section": "00",
                 "section_index": index, "section_total": len(machines)}
        print(f"[ConvAE-SE] Training {mode}/{machine}...")
        tr_wavs = sorted((DATA_ROOT / f"{mode}_data/raw" / machine / "train").glob("*.wav"))
        te_wavs = sorted((DATA_ROOT / f"{mode}_data/raw" / machine / "test").glob("*.wav"))
        progress.emit("train_features", **scope, current=0, total=len(tr_wavs), unit="clip")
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
            progress.emit("train", **scope, current=ep - 1, total=epochs, unit="epoch")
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
            progress.emit("validate", **scope, current=ep, total=epochs, unit="epoch")
            model.eval()
            with torch.no_grad():
                xv = x_val.to(device)
                val_loss = F.mse_loss(model(xv), xv).item()
                tr_mean = float(np.mean(tr_losses))
            history.append({
                "loss": tr_mean, "val_loss": val_loss, "recon_loss": tr_mean,
                "recon_loss_source": tr_mean, "recon_loss_target": val_loss,
            })
            progress.emit("epoch", **scope, current=ep, total=epochs, unit="epoch", epoch=ep,
                          train_loss=tr_mean, validation_loss=val_loss)

        _write_log_csv(run_dir / "logs/baseline" / vdt.name(mode, machine) / "log.csv", history)
        progress.emit("score", **scope, current=0, total=len(te_wavs), unit="clip")
        model.eval()
        with torch.no_grad():
            tr_scores = ((model(x_tr.to(device)) - x_tr.to(device)) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
            te_scores = ((model(x_te.to(device)) - x_te.to(device)) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
        thresh = float(np.percentile(tr_scores, 90))
        _write_score_csvs(run_dir, mode, machine, "MSE", [p.name for p in te_wavs], te_scores, thresh)
        (run_dir / "machine-logs").mkdir(parents=True, exist_ok=True)
        (run_dir / "machine-logs" / f"{mode}-{machine}.ok").touch()
        progress.emit("score", **scope, current=len(te_wavs), total=len(te_wavs), unit="clip")

    _summarize_and_register(
        run_dir, "ConvAE-SE", "2D Conv Autoencoder + SE Attention",
        epochs, "MSE", "2D Convolutional Autoencoder with Squeeze-and-Excitation channel attention on 128-band log-Mel",
        progress
    )


def run_resnet_sc_adacos(epochs: int, device: torch.device, run_dir, progress):
    machines = vdt.config()
    all_x, all_y, meta = [], [], []
    machine_data = {}
    for idx, (mode, machine) in enumerate(machines):
        tr_wavs = sorted((DATA_ROOT / f"{mode}_data/raw" / machine / "train").glob("*.wav"))
        te_wavs = sorted((DATA_ROOT / f"{mode}_data/raw" / machine / "test").glob("*.wav"))
        progress.emit("train_features", machine=machine, split=mode, section="00", current=0,
                      total=len(tr_wavs), unit="clip", section_index=idx+1, section_total=len(machines))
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
    scope = {"machine": "Dev + Eval", "section": "joint"}
    for ep in range(1, epochs + 1):
        progress.emit("train", **scope, current=ep - 1, total=epochs, unit="epoch")
        encoder.train()
        criterion.train()
        tr_losses = []
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            emb = encoder(bx)
            loss = criterion(emb, by)
            loss.backward()
            opt.step()
            tr_losses.append(loss.item())
        sched.step()
        progress.emit("validate", **scope, current=ep, total=epochs, unit="epoch")
        encoder.eval()
        with torch.no_grad():
            accumulated = sum(criterion(encoder(x.to(device)), y.to(device)).item() * len(x)
                              for x, y in zip(X_val.split(64), Y_val.split(64), strict=True))
            val_loss = accumulated / len(X_val)
            tr_mean = float(np.mean(tr_losses))
        history.append({
            "loss": tr_mean, "val_loss": val_loss, "recon_loss": tr_mean,
            "recon_loss_source": tr_mean, "recon_loss_target": val_loss,
        })
        progress.emit("epoch", **scope, current=ep, total=epochs, unit="epoch", epoch=ep,
                      train_loss=tr_mean, validation_loss=val_loss)
        print(f"[ResNet-SC-AdaCos] Epoch {ep}/{epochs} | train={tr_mean:.4f} val={val_loss:.4f}", flush=True)

    encoder.eval()
    for index, (mode, machine) in enumerate(machines, 1):
        _write_log_csv(run_dir / "logs/baseline" / vdt.name(mode, machine) / "log.csv", history)
        x_tr, x_te, te_names, tr_wavs = machine_data[(mode, machine)]
        eval_scope = {"machine": machine, "split": mode, "section": "00",
                      "section_index": index, "section_total": len(machines)}
        progress.emit("score", **eval_scope, current=0, total=len(te_names), unit="clip")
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
        progress.emit("score", **eval_scope, current=len(te_names), total=len(te_names), unit="clip")

    _summarize_and_register(
        run_dir, "ResNet-SC-AdaCos (historical)", "Joint-machine ResNet-SE",
        epochs, "MAHALA", "Historical joint dev/eval model with fixed-scale sub-cluster loss and cosine prototype scoring",
        progress
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["convae_se", "resnet_sc_adacos", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    models = {"convae_se": run_convae_se, "resnet_sc_adacos": run_resnet_sc_adacos}
    for name in models if args.model == "all" else (args.model,):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = BENCH_ROOT / f'{name.replace("_", "-")}-e{args.epochs}-{stamp}'
        run_dir.mkdir(parents=True)
        progress = Progress(run_dir)
        status_path = run_dir / "live-run.json"
        write_json(status_path, {"status": "running", "pid": os.getpid()})
        progress.emit("started")
        try:
            models[name](args.epochs, device, run_dir, progress)
        except (Exception, KeyboardInterrupt) as exc:
            progress.emit("failed", error=str(exc))
            write_json(status_path, {"status": "failed", "pid": os.getpid(), "error": str(exc)})
            raise
        progress.emit("complete")
        write_json(status_path, {"status": "complete", "pid": os.getpid()})


if __name__ == "__main__":
    main()
