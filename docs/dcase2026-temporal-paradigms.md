# DCASE 2026 时序范式实验

每个模型读取一段 16 kHz 的机器录音，输出一个连续异常分数。每种新机型和 section 独立拟合。正常录音按片段分成 900 条训练和 100 条验证，保留源域和目标域比例。每种机型的 200 条测试录音仅用于评分。Dev 和 Eval 的机型完全不同。Dev 用来选择方案、分支权重和对照，Eval 使用锁定配置，报告源域 AUC、目标域 AUC、pAUC 与跨机器调和均值 Ω。具体域划分和指标定义见 [DCASE Task 2](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)。

## 输入、模型与消融

| 范式 | 输入与异常分数 | 对照 |
|---|---|---|
| BEATs / M2D + 因果 Transformer | 将整段切成八个不重叠的时间窗，分别编码。预测下一近端窗，计算预测残差。双麦克风版本还给预测器同步的远端窗 | 仅近端、近端历史加远端同步条件、同骨干冻结原型 |
| EAT + 掩码自监督 | 用其余窗口恢复被掩码的 EAT 窗口表征，以恢复误差评分 | 带位置编码、去掉位置编码、冻结原型 |
| FISHER + 高斯状态与马尔可夫转移 | 正常窗口拟合高斯状态，使用窗口偏离和相邻状态转移的负对数概率评分 | 转移权重 0、0.35、1.0，及冻结原型 |
| M2D / CLAP + 潜空间扩散 | 对正常窗口特征加噪并预测噪声。使用三档噪声强度和成对的正负噪声计算残差 | 全窗口加噪、连续两个窗口局部加噪、同骨干冻结原型 |
| NA-BEATs 域对比 + 频带 kNN 或时序分支 | 在正常留出集对各分支做 IQR 校准，再合并同一测试片段的分数 | D5 单支、E6 单支、D5/E6 比 2:1、D5 与各时序分支比 5:1 |

BEATs 双麦克风版本对近端和远端分别编码。预测第 `t` 个近端窗口仅使用 `t` 之前的近端窗口和截至 `t` 的远端窗口。独立窗的编码避免未来近端信号进入输入。CLAP 使用 HTSAT 的上下文帧，先在 16 kHz 波形上取中心至多 10 秒，再重采样、补齐并池化成八个时间位置。CLAP 上的结论对应这套输入与提取方式，与使用完整文件的独立窗模型要分别理解。

任务中的均值级故障、持续窄带变化和短瞬态对分数聚合的要求不同。此外，远端录音包含背景，也可能收到机器信号，远端条件不适合直接当成纯噪声。时序预测可利用转速变化和状态切换，但稳定的异常或持续的新工况同样可能易于预测。实验因此保留按频带检索和域对比作为整段参照。若要验证故障持续时间或转速对方法的影响，需要对应的逐段故障或工况标注。当前评估使用片段级标签。

PaAno 用局部片段嵌入和正常记忆库处理时序异常。UD-ASD 在 DCASE 2022 上用机器条件引导扩散重构。Selective Denoising 研究如何将扩散扰动限制在局部。这些工作支持对照的选型，本研究以统一 DCASE 2026 划分独立实现对应思想。 [PaAno，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5991785875cf5eee9c29e2ed7d26d1c0-Abstract-Conference.html) · [UD-ASD](https://arxiv.org/abs/2607.12576) · [Selective Denoising](https://arxiv.org/abs/2602.23662)

## 完整运行结果

Dev 完成 17 个基础模型和 6 个融合对照，每种配置 3 个种子。锁定后在 Eval 新增 16 个方法的三种子运行。表中两列均为 Ω（%）的均值 ± 样本标准差。D5 与 E6 复用已完成的独立运行。

| 方法 | Dev Ω | Eval Ω |
|---|---:|---:|
| BEATs-Windows-Prototype | 50.87 ± 0.36 | 53.77 ± 0.06 |
| BEATs-CausalTransformer-AR | 50.08 ± 0.13 | 53.32 ± 0.53 |
| BEATs-NearFar-CausalTransformer-AR | 51.90 ± 0.29 | 52.58 ± 0.29 |
| EAT-Windows-Prototype | 49.02 ± 0.29 | 54.15 ± 0.14 |
| EAT-MaskedWindow-SSL | 49.83 ± 0.18 | 52.95 ± 0.48 |
| EAT-MaskedWindow-NoPosition-SSL | 49.85 ± 0.24 | 54.04 ± 0.31 |
| FISHER-Windows-Prototype | 54.16 ± 0.25 | 50.13 ± 0.21 |
| FISHER-GaussianStates-Markov-0 | 48.01 ± 0.57 | 43.17 ± 0.09 |
| FISHER-GaussianStates-Markov-100 | 49.07 ± 0.65 | 45.47 ± 0.27 |
| M2D-Windows-Prototype | 52.69 ± 0.43 | 54.96 ± 0.12 |
| M2D-CausalTransformer-AR | 49.52 ± 0.38 | 53.73 ± 0.21 |
| M2D-Windows-LatentDDPM | 50.80 ± 0.84 | 53.20 ± 0.36 |
| CLAP-TimePatch-Prototype | 52.97 ± 0.26 | 49.05 ± 0.25 |
| CLAP-TimePatch-LatentDDPM | 51.92 ± 0.53 | 48.88 ± 0.17 |
| NA-BEATs 域对比适配（D5） | 61.47 ± 0.44 | **65.53 ± 0.66** |
| NA-BEATs 频带局部密度 kNN（E6） | 63.09 ± 0.21 | 61.51 ± 0.16 |
| NA-BEATs-DomainContrastive-FrequencyKNN | **63.82 ± 0.29** | 65.01 ± 0.34 |
| NA-BEATs-DomainContrastive-Plus-FISHER-GaussianStates-Markov-100 | 61.23 ± 0.39 | 64.61 ± 0.55 |

加入频带 kNN 后，源域 AUC 从 67.21% 升至 70.38%，目标域 AUC 从 69.01% 降至 64.24%，Eval Ω 下降 0.52 个百分点。FISHER 转移模型较不含转移的高斯状态提高 2.29 个百分点，最高仍是同骨干的冻结原型。远端条件让 BEATs 自回归在 Dev 提升 1.82 个百分点，Eval 下降 0.74 个百分点。D5 与 DCASE 2026 榜首 70.241% 相差 4.71 个百分点。 [DCASE 2026 Task 2 榜单](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results)

新增神经候选在 Dev 和 Eval 共留下 294 条机型与种子损失曲线，最后十轮相对改善均未超过 0.2%。用于对照的 D5 沿用 240 轮上限，其中一条 Eval 曲线的尾段改善超过该阈值。所有损失与停止原因均保存。服务器并行执行独立实验，Dev 批次 GPU 利用率中位数为 90.5%，峰值 100%。Eval 峰值 99%，在短头拟合、缓存读取和评分阶段利用率明显降低。

## 从任务出发的进一步假设

当前时序输入用八个等分窗口，主要缺少两个可观测量。第一，机器的周期常随转速伸缩。用正常近端音频的基频或自相关峰对齐窗口，再在相同周期相位比较频带残差，可检验快慢运行是否被误报成异常。第二，参考通道中的机器分量随频段与噪声源位置变化。可按短时互谱相干性估计远端参考的可靠程度，并与近端单输入作匹配消融。两种假设都可以先在 Dev 比较固定窗口、周期对齐和自适应参考，使用相同输入文件与正常留出集锁定判断标准。

## 运行与记录

用种子 42、13711、2026。神经模型上限 120 轮，至少训练 30 轮，验证损失在 20 轮内没有超过 0.2% 的相对改进时早停，评分使用最低正常验证损失对应的模型。原型方法拟合正常窗口，状态模型拟合正常窗口分布和转移。它们不产生逐 epoch 神经损失。保留配置、分数、曲线、事件与停止轮次。权重用于运行内选择，沿用默认按需存盘。

每个方法配置位于 `configs/experiments/dcase2026-<方法>.toml`。在已设置数据目录、特征/权重缓存和运行目录的服务器环境执行以下命令。第一条以 BEATs 为例完成训练、正常验证和 Dev 打分。用 `scripts/temporal_paradigm_study.py` 的 `BASE` 中各方法配置完成候选训练后，后续命令将搜索 Dev 融合、运行锁定的 Eval 并归档。

```bash
PYTHONPATH=src python -m acoustic_recognition.experiment run \
  configs/experiments/dcase2026-BEATs-NearFar-CausalTransformer-AR.toml --split dev --seed 42
report="$ACOUSTIC_EXPERIMENT_HOME/reports/aaai-temporal-paradigms"
PYTHONPATH=src python scripts/temporal_paradigm_study.py "$report" \
  --six-directions "$ACOUSTIC_EXPERIMENT_HOME/reports/aaai-six-directions"
PYTHONPATH=src python scripts/run_aaai_study.py "$report/frozen-eval.toml"
PYTHONPATH=src python scripts/report_temporal_paradigms.py "$report"
```

`frozen-eval.toml` 保存锁定配置与权重比。`comparison.csv` 保存按方法与划分汇总的均值及样本标准差，`metrics-per-machine-and-seed.csv` 保存逐机型与种子指标，`training-stopping.csv` 记录训练轮次和最后十轮的验证改善，`input-output-audit.csv` 核对原始音频、分组、缓存形状和逐条分数，并重算 Ω。
