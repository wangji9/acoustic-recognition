"""Render a paired Dev case and a causal spectral forecast from a saved normal-only fit."""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy import signal
import soundfile as sf
import torch
from torchaudio.functional import melscale_fbanks

from acoustic_recognition.benchmark_data import sections
from acoustic_recognition.models.transition_density import conditional, log_gaussian, sequence


COLORS = ("#0072b2", "#d55e00")
LABELS = ("Normal", "Anomalous")
DB = 10 / np.log(10)


def records(path, machine):
    with path.open() as stream:
        return [r for r in csv.DictReader(stream) if r["machine"] == machine]


def select_pair(run, machine, domain, focus):
    rows = [r for r in records(run / "predictions.csv", machine) if r["domain"] == domain]
    pools = [sorted((r for r in rows if int(r["label"]) == i), key=lambda r: float(r["score"])) for i in (0, 1)]
    index = int(focus == "miss")
    primary = pools[index][0 if index else -1]
    attribute = primary["file"].split("_", 6)[-1]
    pool = [r for r in pools[1-index] if r["file"].split("_", 6)[-1] == attribute] or pools[1-index]
    pair = [primary, primary]
    pair[1-index] = pool[len(pool)//2]
    val = run / "validation_scores.csv"
    threshold = float(np.quantile([float(r["score"]) for r in records(val, machine)], .95)) if val.exists() else None
    return pair, threshold


def fusion_breakdown(run, machine, pair):
    config = json.loads((run/"config.json").read_text())
    if config.get("model")!="fusion" or config.get("method") not in ("equal","relative_spread"):
        return None
    if config.get("normalization") not in ("p95","iqr","zscore"):
        return None
    validation = []
    for branch in records(run/"calibration.csv",machine):
        member = run.parent/branch["member"]
        weight,center,scale = (float(branch[k]) for k in ("weight","center","scale"))
        def weighted(score):
            return weight*(float(score)-center)/scale
        scores={r["file"]:r["score"] for r in records(member/"predictions.csv",machine)}
        for r in pair:
            r.setdefault("branches",[]).append(dict(method=branch["member"].split("_",1)[1].rsplit("_s",1)[0],
                                                    weight=weight,contribution=weighted(scores[r["file"]])))
        path=member/"validation_scores.csv"
        validation.append({r["file"]:weighted(r["score"]) for r in records(path,machine)} if path.exists() else {})
    if validation and validation[0] and all(v.keys()==validation[0].keys() for v in validation):
        return float(np.quantile([sum(v[k] for v in validation) for k in validation[0]],.95))
    return None


def acoustic_figure(waves, fs, title, path):
    fig, axes = plt.subplots(4, 2, figsize=(11, 10), layout="constrained")
    grid = axes[1,0].get_subplotspec().get_gridspec()
    for ax in axes[1]:
        ax.remove()
    welch = fig.add_subplot(grid[1,:])
    spectra, mels = [], []
    for i, x in enumerate(waves):
        n = 128
        chunks = x[:len(x)//n*n].reshape(-1, n)
        t = (np.arange(len(chunks))+.5)*n/fs
        ax = axes[0,i]
        ax.fill_between(t, chunks.min(1), chunks.max(1), color=COLORS[i], linewidth=.35)
        ax.set(title=LABELS[i]+" waveform", xlabel="Time (s)", ylabel="Amplitude (FS)")
        f, p = signal.welch(x, fs, window="hann", nperseg=1024, noverlap=512, detrend=False)
        welch.plot(f/1000, 10*np.log10(np.maximum(p, 1e-16)), color=COLORS[i], label=LABELS[i], lw=1)
        f, t, p = signal.spectrogram(x, fs, window="hann", nperseg=1024, noverlap=768, detrend=False, scaling="density")
        spectra.append((f,t,10*np.log10(np.maximum(p, 1e-16))))
        mel = melscale_fbanks(len(f), 0, fs/2, 128, fs).numpy().T @ p
        mels.append(10*np.log10(np.maximum(mel, 1e-16)))
    ymax = max(abs(x).max() for x in waves)*1.05
    welch.set(title="Welch power spectral density", xlabel="Frequency (kHz)", ylabel="dBFS/Hz", xlim=(0,fs/2000))
    welch.legend(ncol=2)
    high = np.ceil(max(x[2].max() for x in spectra)/5)*5
    ref = max(m.max() for m in mels)
    for i,(f,t,p) in enumerate(spectra):
        duration = len(waves[i])/fs
        axes[0,i].set(xlim=(0,duration), ylim=(-ymax,ymax))
        stft = axes[2,i].pcolormesh(t, f/1000, p, shading="nearest", rasterized=True, vmin=high-80, vmax=high)
        mel = axes[3,i].pcolormesh(t, np.arange(128), mels[i]-ref, shading="nearest", rasterized=True, vmin=-80,vmax=0)
        axes[2,i].set(title=LABELS[i]+" STFT", ylabel="Frequency (kHz)", xlabel="Time (s)", xlim=(0,duration))
        axes[3,i].set(title=LABELS[i]+" log-Mel power", ylabel="Mel band", xlabel="Time (s)", xlim=(0,duration))
    fig.colorbar(stft, ax=list(axes[2]), label="dBFS/Hz")
    fig.colorbar(mel, ax=list(axes[3]), label="dB re pair max")
    fig.suptitle(title)
    fig.savefig(path, dpi=116)
    plt.close(fig)


def forecast(features, state, lag, channel):
    x = sequence(features, "cpu")
    _, y, mass, component = conditional(x, state, lag)
    weights = mass.log_softmax(-1)
    mu = (weights.exp().unsqueeze(-1)*component).sum(-2)
    inv = torch.linalg.pinv(state["projection"])
    band = slice(channel*256, (channel+1)*256)
    measured = x[:,:,band]
    predicted = (mu @ inv + state["mean"])[:,:,band]
    representable = (y @ inv + state["mean"])[:,:,band]
    nll = -(weights + log_gaussian(y.unsqueeze(-2)-component, state["innovation"])).logsumexp(-1)/y.size(-1)
    return tuple(a.numpy() for a in (measured*DB, predicted*DB, representable*DB, nll))


def prediction_figure(section, pair, predictor, channel, fs, durations, path):
    state = torch.load(predictor/"checkpoints"/(section.key+".pt"), map_location="cpu", weights_only=True)
    cfg = json.loads((predictor/"config.json").read_text())
    lag = cfg["lag"]
    cache = Path(os.environ["ACOUSTIC_FEATURE_CACHE"])/"dcase2026/dev"/cfg["feature"]
    held = {r["file"] for r in records(predictor/"validation_scores.csv", section.machine)}
    def features(split, files):
        paths = getattr(section,split)
        idx = {p.name:i for i,p in enumerate(paths)}
        return np.load(cache/(section.key+"-"+split+".npy"), mmap_mode="r")[[idx[x] for x in files]]
    normal, expected, _, vnll = forecast(features("train", sorted(held)), state, lag, channel)
    # Eight adjacent model bands form a 250 Hz region. Calibrate on held-out normal windows.
    def patches(residual):
        return np.abs(residual).reshape(*residual.shape[:-1],32,8).mean(-1)
    baseline = np.quantile(patches(normal[:,lag:]-expected), .95, axis=(0,1)).clip(.01)
    actual, pred, projected, nll = forecast(features("test", [r["file"] for r in pair]), state, lag, channel)
    residual = actual[:,lag:]-pred
    ratio = patches(residual)/baseline
    details = []
    fig, axes = plt.subplots(4,2,figsize=(11,9),layout="constrained")
    low, high = np.percentile(np.concatenate([actual.ravel(),pred.ravel()]), [1,99])
    lim = max(1,np.percentile(np.abs(residual),99))
    freq_step = fs/2000/32
    for i in range(2):
        end = durations[i]
        step = end/actual.shape[1]
        start = lag*step
        ti,fi = np.unravel_index(ratio[i].argmax(),ratio[i].shape)
        left, bottom = (int(ti)+lag)*step, int(fi)*freq_step
        for row, (values, t0, name) in enumerate([(actual[i],0,"Observed"),(pred[i],start,"Forecast from past"),
                                                    (residual[i],start,"Observed minus forecast")]):
            ax = axes[row,i]
            if t0:
                ax.axvspan(0,t0,color="#ededed")
            im = ax.imshow(values.T, origin="lower", interpolation="nearest", aspect="auto",
                           extent=(t0,end,0,fs/2000), vmin=-lim if row==2 else low,
                           vmax=lim if row==2 else high,cmap="RdBu_r" if row==2 else "viridis")
            if row==0:
                power_map = im
            ax.set(xlim=(0,end),title=LABELS[i]+" | "+name,ylabel="Frequency (kHz)")
        axes[2,i].add_patch(Rectangle((left,bottom),step,freq_step,fill=False,ec="black",lw=2))
        ax = axes[3,i]
        t=(np.arange(len(nll[i]))+lag+.5)*step
        ax.step(t,nll[i],where="mid",color=COLORS[i],label="Window score (both mics)")
        ax.axhline(np.quantile(vnll,.95),ls="--",color="#475569",label="Normal window P95")
        ax.set(xlim=(0,end),xlabel="Time (s)",ylabel="NLL / latent dim")
        ax.legend(fontsize=8)
        details.append(dict(t0=left,t1=left+step,hz0=bottom*1000,hz1=(bottom+freq_step)*1000,
                            p95_ratio=float(ratio[i,ti,fi]),residual_db=float(np.abs(residual[i]).mean()),
                            projection_mae_db=float(np.abs(actual[i,lag:]-projected[i]).mean()),
                            dynamics_mae_db=float(np.abs(projected[i]-pred[i]).mean()), model_score=float(nll[i].mean()),
                            trace=dict(first_window=lag, window_seconds=step, frequency_hz=((np.arange(256)*4+2.5)*fs/2048).tolist(),
                                       observed=actual[i,lag:].astype(float).round(2).tolist(),
                                       forecast=pred[i].astype(float).round(2).tolist(),
                                       window_nll=nll[i].astype(float).round(5).tolist())))
    fig.colorbar(power_map,ax=list(axes[:2,:].flat),label="FFT band power (dB re 1)")
    fig.colorbar(im,ax=list(axes[2]),label="Residual (dB)")
    fig.suptitle(section.machine+" | One-step normal spectral forecast | P1, seed 42")
    fig.savefig(path,dpi=116)
    plt.close(fig)
    return details


def render(run,predictor,machine,domain,channel,focus,out):
    pair, threshold = select_pair(run,machine,domain,focus)
    fused_threshold = fusion_breakdown(run,machine,pair)
    if fused_threshold is not None:
        threshold = fused_threshold
    section = next(s for s in sections(Path(os.environ["ACOUSTIC_DATA_ROOT"]),"dcase2026","dev") if s.machine==machine)
    wavs = {p.name:p for p in section.test}
    waves = []
    for r in pair:
        wave,fs = sf.read(wavs[r["file"]],dtype="float32",always_2d=True)
        waves.append(wave[:,channel])
    title = f"{machine} | Dev test, {domain} domain | {fs/1000:g} kHz, channel {channel}"
    acoustic_figure(waves,fs,title,out/"comparison.png")
    details = prediction_figure(section,pair,predictor,channel,fs,[len(w)/fs for w in waves],out/"forecast.png")
    info = dict(machine=machine,domain=domain,channel=channel,run=run.name,predictor=predictor.name,threshold=threshold,
                pair=[dict(**r,diagnosis=d) for r,d in zip(pair,details)])
    (out/"case.json").write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("run","predictor","out"):
        parser.add_argument(arg,type=Path)
    for arg in ("machine","domain","focus"):
        parser.add_argument(arg)
    parser.add_argument("channel",type=int,choices=(0,1))
    args=parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=True)
    render(args.run,args.predictor,args.machine,args.domain,args.channel,args.focus,args.out)
