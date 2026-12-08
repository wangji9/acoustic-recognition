# DCASE 2026 公开音频骨干对照

同一划分、同一近端通道及同一正常参考库协议下，冻结骨干后比较欧氏 kNN 和按域原型。AudioLDM、AudioLDM2 与 TangoFlux 使用作者发布的音频 VAE，取确定性潜变量。Qwen 使用公开 3B 检查点的音频塔，保留生成网络之外的音频表示。TangoFlux 的近端音频复制为模型所需的双通道。指标为三个种子的 Ω 均值，单位为 %。[DCASE 允许的公开资源与任务规则](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)

| 骨干 | Dev kNN | Dev 原型 | Eval 原型 |
| --- | ---: | ---: | ---: |
| BEATs | 56.53 | 57.73 | 54.70 |
| EAT | 53.12 | 53.95 | 54.73 |
| CED | 53.97 | 54.94 | 53.23 |
| FISHER | 52.86 | 56.63 | 49.24 |
| EnCodec | 50.79 | 55.01 | 53.78 |
| LAION-CLAP | 52.30 | 54.04 | 51.19 |
| PANNs CNN14 | 51.19 | 54.42 | 51.08 |
| OpenBEATs | 54.54 | 54.78 | 57.96 |
| MuQ | 53.30 | 54.51 | — |
| Qwen2.5-Omni-3B 音频塔 | 55.05 | 56.33 | 52.62 |
| M2D | 53.68 | 56.88 | — |
| AudioLDM VAE | 53.06 | 56.77 | — |
| AudioLDM2 VAE | 53.75 | 55.85 | — |
| AudioMAE++ Tiny | 53.67 | 53.97 | — |
| Fairseq wav2vec 2.0 Base | 51.86 | 52.98 | 53.40 |
| UniSpeech-SAT | 51.35 | 52.60 | — |
| TangoFlux VAE | 50.83 | 53.65 | — |

更早的 SSLAM 和 DaSheng 分数保留在论文表。Llama 3 和普通 Qwen2.5 需要另行定义 WAV 到模型输入的任务接口。Meta 模型合集以 EnCodec 和 wav2vec 2.0 为代表，Fairseq 模型合集以 wav2vec 2.0 为代表。Audio Flamingo 2、Audiobox、HTS-AT、MGA-CLAP、OpenL3、TMU-XACLE、Tango、VGGish 和 timm 图像骨干暂无独立实测。表中的横线表示该轮未安排对应 Eval。

## 时序模型与预算

| 方法 | Dev Ω (%) |
| --- | ---: |
| 原始波形时间 token Transformer | 48.38 ± 0.18 |
| 双通道 Log-Mel Transformer | 52.72 ± 0.42 |
| 双通道 Log-Mel TCN | 53.27 ± 0.34 |
| NA-BEATs 时间 token Transformer | 54.58 ± 0.14 |
| NA-BEATs Transformer 移除时间位置编码 | 51.02 ± 0.33 |
| NA-BEATs 局部片段替换判别 | 52.71 ± 1.64 |
| Log-Mel 局部片段替换判别 | 49.75 ± 1.55 |

短预算的 NA-BEATs 时间 Transformer 在 18 轮时为 53.17%。采用相同输入和正常验证规则，把训练上限延长到 100 轮后为 54.58%。相同 NA-BEATs token 做时间均值后使用原型得到 60.02%。复现实验保留两种训练预算的完整曲线，以及各机型选中的轮次、实际训练轮数和停止原因。[AAAI 可复现性要求](https://aaai.org/conference/aaai/aaai-27/submission-instructions/)

`$ACOUSTIC_EXPERIMENT_HOME/reports/aaai-round2/` 的 `comparison.csv`、`run-status.csv` 和 `input-output-audit.csv` 保存完整指标、运行状态与核对记录。该轮共核对 216 次成功运行。所有 WAV 输入确认为 16 kHz 双通道，逐段分数的文件名、标签、域与当前划分一致。参见[六方向实验](dcase2026-six-directions.md)的后续优化。
