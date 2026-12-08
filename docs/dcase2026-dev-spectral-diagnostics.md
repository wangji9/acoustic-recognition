# DCASE 2026 Dev spectral diagnostics

Open the **频谱诊断** tab on the training dashboard. Choose a machine, domain, microphone and the run whose scores select the recording pair. The default is the seed-42 single-step spectral predictor. For another method, use **查看该方法的录音诊断** on its heatmap cell. Selecting the lowest-scoring anomaly or highest-scoring normal is a retrospective error inspection. The companion is the median-ranked recording of the opposite label in the same machine and domain, matched on the published attribute suffix when available. A normal-validation P95 sets the displayed operating point. Fused runs without held-out scores show ranks only.

## Reading the panels

For additive fusion with affine calibration, the case card displays the actual weighted score of each branch. When all branches preserve the same held-out recordings, the card reconstructs the fused P95 from those paired normal scores.

- The first figure compares full-scale waveforms, Welch power spectral density, STFT density and 128-band log-Mel power on shared pair-wise scales. The upper waveform envelope preserves the extrema within each displayed group of samples.
- The forecast figure uses the saved `P1-StereoSpectrum-transition_ar-Future` checkpoint, independently of the method that selected the case. Each 10 s recording has 16 non-overlapping spectral windows. Two preceding observations condition a normal-only switching autoregression on 24 PCA coordinates of both microphones. The expected next spectrum is the mixture-weighted forecast mapped back to 256 frequency bands per microphone. Gray denotes the two context windows. The interactive cursor shows the 14 subsequent predictions alongside their observations.
- The residual is observed minus predicted log power in dB. A black box identifies the 0.625 s × 250 Hz region with the largest mean absolute error relative to its frequency-specific normal-validation P95. The region is a model diagnostic. DCASE supplies recording labels, without time-frequency fault annotations. The displayed mean absolute projection and within-subspace errors are separate quantities and do not add linearly.
- The score trace is the model's two-microphone window negative log likelihood per latent dimension. Its mean reproduces the recorded clip score for the diagnostic predictor. The plotted threshold on this trace is the pooled normal **window** P95. The classification card uses normal **recording** P95.

## Server reproduction

From the repository with the experiment environment active and `ACOUSTIC_RUN_ROOT`, `ACOUSTIC_DATA_ROOT` and `ACOUSTIC_FEATURE_CACHE` configured:

```bash
r="$ACOUSTIC_EXPERIMENT_HOME/reports/aaai-dev-paradigms"
python scripts/dev_paradigm_study.py "$r" --workers 3
python -m acoustic_recognition.experiment run "$r/configs/P1-StereoSpectrum-transition_ar-Future.toml" --split dev --seed 42 --keep-checkpoints
python scripts/dev_paradigm_study.py "$r" --transport
python scripts/dev_paradigm_study.py "$r" --patch
python scripts/dev_paradigm_study.py "$r" --cyclic
python scripts/dev_paradigm_study.py "$r" --forecast-density
python scripts/dev_paradigm_study.py "$r" --canonical
python scripts/dev_paradigm_study.py "$r" --cyclic-fusion
```

The cyclic fusion also uses completed D5 and E6 branch runs. The web service launches the renderer with `ACOUSTIC_DIAGNOSTIC_PYTHON` or the server study environment at `$ACOUSTIC_EXPERIMENT_HOME/nassl-env/bin/python`. PNGs and numeric window traces are written on demand inside `reports/aaai-dev-paradigms/spectra/window-traces/<predictor-run>/<case-run>/<machine>/<domain>-ch<channel>-<focus>/`. The run folders retain raw predictions and split membership. The report contains the three-seed comparison, machine-by-seed metrics and matched old/new alarm counts.

## Measured Dev results

Percentages are means of the official-style seven-machine Dev Ω over seeds 42, 13711 and 2026. Dev test labels informed the sequence of research decisions. These values describe exploratory Dev performance.

| Method or objective | Dev Ω (%) |
|---|---:|
| Switching spectral AR, future NLL | 46.51 |
| AR, normal density of recording mean NLL | 49.36 |
| AR, normal density of the innovation statistics | 54.33 |
| Conditional Gaussian diffusion, future denoising error | 46.40 |
| Diffusion, normal density of recording mean error | 49.16 |
| Diffusion, normal density of the innovation statistics | 54.35 |
| NA-BEATs patch metric, common training objective | 61.44 |
| Patch metric with future contrast | 61.47 |
| Patch metric with conditional denoising | 61.25 |
| Patch metric with CLAP text distillation | 61.59 |
| Patch metric with active band acquisition | 60.80 |
| Patch metric with microphone gain intervention | 59.28 |
| NA-BEATs and cyclic acoustics, separate whitened views | 58.55 |
| Canonical shared coordinates / disagreement coordinates | 56.68 / 55.79 |
| D5 + E6 + stereo cyclic local density, fixed 2:1:1 weights | 64.52 ± 0.29 |

For bearingEmu source anomaly 0024, seed 42, the strongest channel-0 residual is 0.94 times the corresponding held-out normal P95. Across all seven machines, 32 of 700 anomalies fall below the original AR model's normal P5. The new recording-density model still misses all 32 at its own normal P95, although overall anomaly detections rise from 112 to 201. Download the matched audit to inspect normal false alarms and the other seeds. The spectral predictor cannot localize the underlying mechanical fault from this evidence.
