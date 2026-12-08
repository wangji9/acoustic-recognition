"""Scan all configured acoustic datasets and generate MATLAB-style statistics & acoustic comparison figures."""

from __future__ import annotations

import json
import os
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
import matplotlib.pyplot as plt

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from matlab_style import MATLAB_BLUE, MATLAB_ORANGE, MATLAB_GREEN, MATLAB_PURPLE, apply_matlab_style, save_matlab_fig

PROJECT = SCRIPTS_DIR.parent
CONFIG_PATH = PROJECT / "configs/datasets.toml"
OUT_DIR = PROJECT / "artifacts/datasets"
FIG_DIR = OUT_DIR / "figures"

apply_matlab_style()


def _parse_dcase_or_mimii_wav(rel_parts: tuple[str, ...], filename: str):
    """Infer machine, split, domain, and label from standard DCASE/MIMII-DUE directory/file naming."""
    split = "other"
    machine = "unknown"
    for p in rel_parts:
        low = p.lower()
        if low in ("train", "test", "source_test", "target_test"):
            split = low
        elif low in ("dev", "additional_train", "eval"):
            pass
    # Machine is usually the folder immediately containing train/test or dev_data_<machine>
    for idx, p in enumerate(rel_parts):
        if p.lower() in ("train", "test", "source_test", "target_test") and idx >= 1:
            machine = rel_parts[idx - 1]
            break
    if machine == "unknown" and len(rel_parts) >= 2:
        machine = rel_parts[-2]

    domain = "unknown"
    label = "unknown"
    fname = filename.lower()
    if "_source_" in fname or "source_test" in rel_parts:
        domain = "source"
    elif "_target_" in fname or "target_test" in rel_parts:
        domain = "target"
    if "_normal_" in fname:
        label = "normal"
    elif "_anomaly_" in fname:
        label = "anomaly"
    elif split == "train":
        label = "normal"
    return machine, split, domain, label


def scan_datasets() -> dict:
    with CONFIG_PATH.open("rb") as fh:
        cfg = tomllib.load(fh)
    root = Path(os.environ.get("ACOUSTIC_DATA_ROOT", cfg["root"])).expanduser()
    datasets_out = {}

    for key, rel in cfg["datasets"].items():
        base = root / rel
        if not base.is_dir():
            datasets_out[key] = {"path": str(base), "available": False, "total_wavs": 0, "machines": {}}
            continue

        machines = defaultdict(lambda: {
            "total": 0, "train": 0, "test": 0, "normal": 0, "anomaly": 0, "unknown_label": 0,
            "source": 0, "target": 0, "total_duration_sec": 0.0,
            "sample_rates": set(), "channels": set(),
            "sample_normal": None, "sample_anomaly": None,
        })
        total_wavs = 0
        total_dur = 0.0

        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fname in sorted(filenames):
                if not fname.lower().endswith(".wav"):
                    continue
                fpath = Path(dirpath) / fname
                rel_parts = fpath.relative_to(base).parts[:-1]
                machine, split, domain, label = _parse_dcase_or_mimii_wav(rel_parts, fname)
                try:
                    info = sf.info(str(fpath))
                    dur = float(info.frames) / float(info.samplerate) if info.samplerate else 0.0
                    sr = int(info.samplerate)
                    ch = int(info.channels)
                except Exception:
                    dur, sr, ch = 0.0, 0, 0

                m = machines[machine]
                m["total"] += 1
                if split == "train":
                    m["train"] += 1
                else:
                    m["test"] += 1
                if label == "normal":
                    m["normal"] += 1
                    if m["sample_normal"] is None and split != "train":
                        m["sample_normal"] = str(fpath)
                elif label == "anomaly":
                    m["anomaly"] += 1
                    if m["sample_anomaly"] is None:
                        m["sample_anomaly"] = str(fpath)
                else:
                    m["unknown_label"] += 1

                if domain == "source":
                    m["source"] += 1
                elif domain == "target":
                    m["target"] += 1

                m["total_duration_sec"] += dur
                if sr:
                    m["sample_rates"].add(sr)
                if ch:
                    m["channels"].add(ch)

                total_wavs += 1
                total_dur += dur

        machines_clean = {}
        for mname in sorted(machines):
            m = machines[mname]
            machines_clean[mname] = {
                "total": m["total"],
                "train": m["train"],
                "test": m["test"],
                "normal": m["normal"],
                "anomaly": m["anomaly"],
                "unknown_label": m["unknown_label"],
                "source": m["source"],
                "target": m["target"],
                "total_duration_hours": round(m["total_duration_sec"] / 3600.0, 2),
                "sample_rates": sorted(m["sample_rates"]),
                "channels": sorted(m["channels"]),
                "sample_normal": m["sample_normal"],
                "sample_anomaly": m["sample_anomaly"],
            }

        datasets_out[key] = {
            "path": str(base),
            "available": total_wavs > 0,
            "total_wavs": total_wavs,
            "total_duration_hours": round(total_dur / 3600.0, 2),
            "machine_count": len(machines_clean),
            "machines": machines_clean,
        }

    return {"datasets": datasets_out}


def plot_dataset_overview(summary: dict):
    """Generate MATLAB-style multi-dataset & per-machine sample count figures."""
    active = {k: v for k, v in summary["datasets"].items() if v["available"]}
    if not active:
        return []

    generated = []
    # 1. Cross-dataset total WAVs & hours
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    keys = list(active.keys())
    wavs = [active[k]["total_wavs"] for k in keys]
    hours = [active[k]["total_duration_hours"] for k in keys]
    x = np.arange(len(keys))

    bars1 = ax1.bar(x, wavs, width=0.52, color=MATLAB_BLUE, edgecolor="#111111", linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(keys)
    ax1.set_ylabel("Audio Files (WAV)")
    ax1.set_title("(a) Total Audio Clips per Dataset")
    for b, v in zip(bars1, wavs):
        ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=8.5)

    bars2 = ax2.bar(x, hours, width=0.52, color=MATLAB_ORANGE, edgecolor="#111111", linewidth=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(keys)
    ax2.set_ylabel("Total Duration (hours)")
    ax2.set_title("(b) Total Audio Duration per Dataset")
    for b, v in zip(bars2, hours):
        ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} h", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("Multi-Dataset Acoustic Inventory Overview", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = FIG_DIR / "dataset_overview.png"
    save_matlab_fig(fig, out_path)
    generated.append(out_path.name)

    # 2. Per-dataset machine breakdown
    for ds_key, ds_info in active.items():
        machines = ds_info["machines"]
        if not machines:
            continue
        names = list(machines.keys())
        train_c = [machines[m]["train"] for m in names]
        test_c = [machines[m]["test"] for m in names]
        idx = np.arange(len(names))

        fig, ax = plt.subplots(figsize=(max(8.5, len(names) * 0.85), 4.2))
        w = 0.38
        ax.bar(idx - w / 2, train_c, width=w, color=MATLAB_BLUE, edgecolor="#111111", linewidth=0.6, label="Train")
        ax.bar(idx + w / 2, test_c, width=w, color=MATLAB_ORANGE, edgecolor="#111111", linewidth=0.6, label="Test")
        ax.set_xticks(idx)
        ax.set_xticklabels(names, rotation=28, ha="right")
        ax.set_ylabel("Number of WAVs")
        ax.set_title(f"{ds_key} | Machine-Type Split Distribution ({ds_info['total_wavs']:,} clips, {ds_info['total_duration_hours']} h)")
        ax.legend(loc="upper right")
        fig.tight_layout()
        p = FIG_DIR / f"dataset_{ds_key}_breakdown.png"
        save_matlab_fig(fig, p)
        generated.append(p.name)

    return generated


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 128, fmin: float = 0.0, fmax: float | None = None):
    if fmax is None:
        fmax = sr / 2.0
    def hz_to_mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel_to_hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_m_minus, f_m, f_m_plus = bins[m - 1], bins[m], bins[m + 1]
        for k in range(f_m_minus, f_m):
            if f_m != f_m_minus:
                fb[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus != f_m:
                fb[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)
    return fb


def plot_acoustic_comparison(ds_key: str, machine: str, normal_wav: Path, anomaly_wav: Path):
    """Generate 7-panel MATLAB-style Normal vs Anomalous acoustic comparison matching reference style."""
    x_n, sr_n = sf.read(str(normal_wav), dtype="float64", always_2d=True)
    x_a, sr_a = sf.read(str(anomaly_wav), dtype="float64", always_2d=True)
    sig_n = x_n[:, 0]
    sig_a = x_a[:, 0]
    sr = sr_n

    t_n = np.arange(len(sig_n)) / sr
    t_a = np.arange(len(sig_a)) / sr
    amp_lim = max(np.max(np.abs(sig_n)), np.max(np.abs(sig_a)), 1e-6) * 1.08

    n_fft = 1024
    hop = 512
    win = signal.windows.hann(n_fft, sym=False)

    f_psd_n, p_psd_n = signal.welch(sig_n, fs=sr, window=win, nperseg=n_fft, noverlap=n_fft - hop, scaling="density")
    f_psd_a, p_psd_a = signal.welch(sig_a, fs=sr, window=win, nperseg=n_fft, noverlap=n_fft - hop, scaling="density")
    psd_n_db = 10.0 * np.log10(np.maximum(p_psd_n, 1e-18))
    psd_a_db = 10.0 * np.log10(np.maximum(p_psd_a, 1e-18))

    f_stft, t_stft_n, Z_n = signal.stft(sig_n, fs=sr, window=win, nperseg=n_fft, noverlap=n_fft - hop, boundary=None)
    _, t_stft_a, Z_a = signal.stft(sig_a, fs=sr, window=win, nperseg=n_fft, noverlap=n_fft - hop, boundary=None)
    # Power spectral density in dBFS/Hz
    win_norm = np.sum(win ** 2) * sr
    S_n = (np.abs(Z_n) ** 2) / win_norm
    S_a = (np.abs(Z_a) ** 2) / win_norm
    if Z_n.shape[0] > 2:
        S_n[1:-1] *= 2.0
        S_a[1:-1] *= 2.0
    S_n_db = 10.0 * np.log10(np.maximum(S_n, 1e-18))
    S_a_db = 10.0 * np.log10(np.maximum(S_a, 1e-18))
    stft_vmax = max(np.percentile(S_n_db, 99.8), np.percentile(S_a_db, 99.8))
    stft_vmin = stft_vmax - 80.0

    # 128-band log-Mel power (dB re. pair maximum)
    mel_fb = _mel_filterbank(sr, n_fft, n_mels=128)
    M_n = mel_fb @ (np.abs(Z_n) ** 2)
    M_a = mel_fb @ (np.abs(Z_a) ** 2)
    pair_max = max(np.max(M_n), np.max(M_a), 1e-18)
    M_n_db = 10.0 * np.log10(np.maximum(M_n / pair_max, 1e-8))
    M_a_db = 10.0 * np.log10(np.maximum(M_a / pair_max, 1e-8))

    fig = plt.figure(figsize=(11.5, 9.6))
    gs = fig.add_gridspec(4, 2, height_ratios=[0.95, 0.95, 1.15, 1.15], hspace=0.45, wspace=0.12)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
    ax_a.plot(t_n, sig_n, color=MATLAB_BLUE, linewidth=0.45)
    ax_b.plot(t_a, sig_a, color=MATLAB_ORANGE, linewidth=0.45)
    ax_a.set_ylim(-amp_lim, amp_lim)
    ax_a.set_xlim(0, t_n[-1])
    ax_b.set_xlim(0, t_a[-1])
    ax_a.set_ylabel("Amplitude (FS)")
    ax_a.set_xlabel("Time (s)")
    ax_b.set_xlabel("Time (s)")
    ax_a.set_title("(a) Normal waveform")
    ax_b.set_title("(b) Anomalous waveform")

    ax_c = fig.add_subplot(gs[1, :])
    ax_c.plot(f_psd_n / 1000.0, psd_n_db, color=MATLAB_BLUE, linewidth=1.1, label="Normal")
    ax_c.plot(f_psd_a / 1000.0, psd_a_db, color=MATLAB_ORANGE, linewidth=1.1, label="Anomalous")
    ax_c.set_xlim(0, sr / 2000.0)
    ax_c.set_xlabel("Frequency (kHz)")
    ax_c.set_ylabel("PSD (dBFS/Hz)")
    ax_c.set_title("(c) Welch power spectral density: same units and frequency grid")
    ax_c.legend(loc="upper right", ncol=2)

    ax_d = fig.add_subplot(gs[2, 0])
    ax_e = fig.add_subplot(gs[2, 1], sharey=ax_d)
    im_d = ax_d.imshow(
        S_n_db, origin="lower", aspect="auto", cmap="viridis",
        extent=[0, t_n[-1], 0, sr / 2000.0], vmin=stft_vmin, vmax=stft_vmax
    )
    im_e = ax_e.imshow(
        S_a_db, origin="lower", aspect="auto", cmap="viridis",
        extent=[0, t_a[-1], 0, sr / 2000.0], vmin=stft_vmin, vmax=stft_vmax
    )
    ax_d.set_ylabel("Frequency (kHz)")
    ax_d.set_xlabel("Time (s)")
    ax_e.set_xlabel("Time (s)")
    ax_d.set_title("(d) Normal: STFT power spectral density")
    ax_e.set_title("(e) Anomalous: STFT power spectral density")

    ax_f = fig.add_subplot(gs[3, 0])
    ax_g = fig.add_subplot(gs[3, 1], sharey=ax_f)
    im_f = ax_f.imshow(
        M_n_db, origin="lower", aspect="auto", cmap="viridis",
        extent=[0, t_n[-1], 0, 127], vmin=-80.0, vmax=0.0
    )
    im_g = ax_g.imshow(
        M_a_db, origin="lower", aspect="auto", cmap="viridis",
        extent=[0, t_a[-1], 0, 127], vmin=-80.0, vmax=0.0
    )
    ax_f.set_ylabel("Mel band")
    ax_f.set_yticks([0, 32, 64, 96, 127])
    ax_f.set_xlabel("Time (s)")
    ax_g.set_xlabel("Time (s)")
    ax_f.set_title("(f) Normal: 128-band log-Mel power")
    ax_g.set_title("(g) Anomalous: 128-band log-Mel power")

    # Shared colorbars on the right
    cax1 = fig.add_axes([0.925, 0.32, 0.014, 0.175])
    cb1 = fig.colorbar(im_e, cax=cax1)
    cb1.set_label("PSD (dBFS/Hz)", fontsize=8.5)
    cax2 = fig.add_axes([0.925, 0.11, 0.014, 0.175])
    cb2 = fig.colorbar(im_g, cax=cax2)
    cb2.set_label("Power (dB re. pair maximum)", fontsize=8.5)

    fig.suptitle(
        f"{machine} | Normal-anomalous acoustic comparison",
        x=0.125, y=0.96, ha="left", fontsize=13.5, fontweight="bold"
    )
    fig.text(
        0.125, 0.935,
        f"{ds_key} · {sr // 1000} kHz · channel 0 (left) · full recordings",
        ha="left", fontsize=9.5, color="#475569"
    )
    out_path = FIG_DIR / f"acoustic_{ds_key}_{machine}.png"
    save_matlab_fig(fig, out_path)
    return out_path.name


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = scan_datasets()
    overview_figs = plot_dataset_overview(summary)

    acoustic_figs = []
    for ds_key, ds_info in summary["datasets"].items():
        if not ds_info["available"]:
            continue
        for machine, m_info in ds_info["machines"].items():
            sn = m_info.get("sample_normal")
            sa = m_info.get("sample_anomaly")
            if sn and sa and Path(sn).is_file() and Path(sa).is_file():
                fname = plot_acoustic_comparison(ds_key, machine, Path(sn), Path(sa))
                acoustic_figs.append({"dataset": ds_key, "machine": machine, "figure": fname})

    summary["figures"] = {
        "overview": overview_figs,
        "acoustics": acoustic_figs,
    }
    (OUT_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Dataset analysis complete: {len(overview_figs)} overview figs, {len(acoustic_figs)} acoustic comparison figs")


if __name__ == "__main__":
    main()
