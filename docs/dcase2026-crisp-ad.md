# CRISP-AD for DCASE 2026 Dev

The study uses the seven DCASE 2026 development machines and the repository's normal-only split. Each machine and seed fits on 891 source and 9 target normal recordings, validates on 99 source and 1 target normal recordings, then scores 200 disjoint development test recordings. Seed IDs are 42, 13711 and 2026. Each model receives a recording and emits one anomaly score. Target examples contribute to training and validation through their training-domain metadata. Inference uses the audio alone.

Frozen NA-BEATs receives the synchronized microphone pair. Four disjoint time windows and eight encoder frequency bands retain local timing. A second view measures band-envelope modulation, near and far level, and cross-microphone coherence. A difference between the standard NA-BEATs representation and the representation with attenuated far microphone describes sensitivity to the far channel. Far-channel features describe a different mixture of machine and environmental sound.

## What each experiment changes

| IDs | Implementation | Comparison |
|---|---|---|
| R0, R1, R1f, R1tf, R2 | Cross-attention reads machine reference states and selected adjacent time/frequency tokens. R2 adds simultaneous far-context tokens. The score compares normal-context and background-reference error. | Same feature source, separate time and frequency ablations |
| U1 | Train a per-patch far reliability gate using inter-microphone evidence and a matched microphone-response perturbation. | Near only and direct near/far context |
| R3, R3a | A paired ranking head learns the conditional log odds of controlled synthetic effect versus normal context. Localized perturbations represent short impulses, periodic impacts, sideband redistributions, low-order rotations, broadband friction and shifted resonances. | Six families versus impulse only, and R2 without synthetic supervision |
| R4a, R4 | Fit shared prototype states from normally operating recordings. Model a target offset per state with shrinkage. A counterfactual decoder uses machine context, environmental context and their interaction. | One global prototype with identical score terms |
| R5 | Compare learned normal spectral-token prediction loss against a frozen-token temporal context score. | Ordinary relative and counterfactual scores |
| P2, U2 | Train a 128-dimensional conditional coupling flow and a variance-preserving denoiser. Compare flow NLL, denoising error and divergence in the flow latent space. U2 combines localized upper-tail and whole-clip evidence. | Matched generative heads and aggregation |
| P3, U3 | Teach the interface with six measured acoustic concepts. U3 adds frozen CLAP language guidance on the observed normal recordings. Condition the prototype density on predicted concepts. | DSP supervision and DSP plus CLAP attribute distillation |
| P4, U4 | Learn expected improvement of the full relative-context score from cheap score, variability, near/far disagreement and coherence. At inference the expensive contextual head runs only for routed recordings. | Cheap only, fixed 40% of clips, calibration-targeted adaptive selection and full computation |
| U5, U5d | Learn reliability and selective environmental invariance while preserving paired mechanical evidence. A mixture of residual score experts models alternative effects. U5d adds ranking distillation from relative, counterfactual and concept evidence. | With and without multi-teacher rank distillation |
| P5 manifold | Estimate a shared frequency-band normal distribution conditioned on inferred operating states. Adapt target centers with shrinkage and examine source-only and target-calibrated models. | Shared fit and target shrinkage |
| P5 band stability | Learn per-band reliability from leave-one-out errors on normal reference recordings. Stabilize sparse frequency evidence using the allowable source/target variation. | Existing frequency backends and their cyclic fusion |
| U6, R6 | Learn CRISP score weights by ranking matched synthetic pairs of held-out normals. Compare each paradigm's complement with fixed strong NA-BEATs and cyclic branches. | Single scores, matched physical-only controls and normal-calibrated fusion |

The physics-guided experiments perturb normalized modulation descriptors. They approximate effects such as impulses and resonances and provide proxy supervision. The residual experts score conditional evidence from those effects. A paired surrogate perturbation cannot establish the physical cause of a DCASE recording label.

## Reproduction and diagnostics

```bash
r="$ACOUSTIC_EXPERIMENT_HOME/reports/aaai-dev-paradigms"
python scripts/prepare_semantic_prompts.py --acoustic-attributes
for stage in context pairing structured generative routing refinement manifold weighting fusion controls complements; do
    python scripts/crisp_ad_study.py "$r" --stage "$stage" --workers 3
done
```

The fusion stages require the already recorded D5, E6, balanced frequency-bank, cyclic-spectrum and harmonic-trajectory branch runs. Each stage resumes completed seeds. Use the same environment and feature cache as the previous Dev runs. Experimental configurations and all completed results are stored under `reports/aaai-dev-paradigms`. Model training history, the chosen epoch, validation scores and test scores are in the corresponding `runs/dcase2026/dev` folders.

The dashboard reports the official Ω as the harmonic mean of source AUC, target AUC and pooled standardized pAUC across all seven machines. Official source and target ROC compare the corresponding domain's normals with all anomalies. The separate within-domain CSV compares normals and anomalies from the same domain. Its pAUC columns are additional diagnostics. The top and bottom ranked cases remain inspectable for every machine and seed.

The four-part diagnostic image contains official ROC with a low-FPR inset, domain-separated histograms, per-machine boxplots and E6 band separation. Boxplots use test-normal IQR to show scale comparably across machines. This is a descriptive plot. E6 band data were replayed from the saved seed-42 split and the mean across bands was checked against the archived branch scores.

## Sources

- [DCASE 2026 Task 2 data and evaluation protocol](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)
- [MERL DCASE 2026 Task 2 report](https://www.merl.com/publications/TR2026-100)
- [TimeRCD, ICML 2026 proceedings](https://proceedings.mlr.press/v306/lan26b.html)
- [CAPS](https://jalammar.github.io/neurips_2026/p/151678/) · [dStructAD](https://jalammar.github.io/neurips_2026/p/150983/) · [GAPS](https://jalammar.github.io/neurips_2026/p/150837/) · [Flow+Diff](https://jalammar.github.io/neurips_2026/p/152468/) · [STAR](https://jalammar.github.io/neurips_2026/p/153598/) · [AnoMix](https://jalammar.github.io/neurips_2026/p/151289/)
