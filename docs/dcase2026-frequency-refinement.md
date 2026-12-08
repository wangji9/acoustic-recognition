# DCASE 2026 频带融合改进与谐波时序实验

起点是 `NA-BEATs-DomainContrastive-FrequencyKNN`。它用同一机型的正常验证集做 IQR 标定，再以 2:1 融合 NA-BEATs 域对比适配分数（D5）与频带局部密度 kNN 分数（E6）。原方法的 Dev Ω 为 63.82 ± 0.29%，Eval Ω 为 65.01 ± 0.34%。D5 单支的 Eval Ω 为 65.53 ± 0.66%。

训练输入是每个机型的双声道 16 kHz 正常 WAV。按域分层保留 100 条正常录音做验证，另外 900 条拟合。输出是每条 WAV 的连续异常分数。模型与融合配置通过 Dev 排序后锁定。Eval 是机型分离的公开评估集，本次复用该基准进行确认性比较。打分函数只接收音频表征或分数。评估录音的异常标签和域标注用于计算指标及事后错误分析。 [DCASE 2026 Task 2 协议](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)

## 原融合的错误样本

先对 Dev 的 1,400 条录音和 3 个种子核对同文件的 D5、E6 和融合分数。对每条正常样本统计其分数高于异常样本的比例，对异常样本统计其分数低于目标域正常样本的比例。另用各模型正常验证分数的 P95 定义诊断阈值。这个阈值用来查看错误样本，论文主结果沿用阈值无关的 Ω。

| Dev 机型与正常样本域 | D5 误报率 | E6 误报率 | 原融合误报率 |
|---|---:|---:|---:|
| ToyCar 源域 | 13.3% | 87.3% | 60.0% |
| ToyCarEmu 源域 | 20.0% | 89.3% | 58.7% |
| sliderEmu 目标域 | 16.7% | 41.3% | 30.0% |
| gearboxEmu 目标域 | 20.0% | 36.0% | 20.0% |

- ToyCar 源域排名恶化最大的 5 条正常片段，每条有 5–7 个频带在三个种子中同时超过正常验证 P95。ToyCarEmu 对应的 5 条为 6–8 个频带。对这些样本，频带分支的偏高同时出现在多个频带。
- `sliderEmu/section_00_target_test_normal_0007_noAttribute.wav` 的目标域错误排序比例相对 D5 增加 42.3 个百分点。E6 有 4 个频带在三个种子中都超阈值，融合把该录音推过了 P95。
- `sliderEmu/section_00_target_test_anomaly_0020_noAttribute.wav` 的目标域错误排序比例增加 39.3 个百分点。E6 八个频带中最高的平均正常验证分位也只有 35.7%，融合进一步压低了该异常样本的分数。
- `gearboxEmu/section_00_target_test_normal_0024_pro_y.wav` 的目标域错误排序比例增加 34.0 个百分点。两个频带持续超阈值。文件标明产品属性 `pro_y`，该样本支持检查少样本工况覆盖。

频带序号对应 NA-BEATs 的内部 RDP4 网格。逐带分位以各机型和种子的正常验证集为参考。

配对复核中，`BalancedK1` 把上述 sliderEmu 正常样本排在异常样本前的比例从原融合的 74.3% 降到 19.0%，把 gearboxEmu `pro_y` 正常样本的同类比例从 37.7% 降到 14.0%。sliderEmu 异常样本的反向排序比例从 94.0% 降至 87.3%。引入谐波自编码器的三支融合把该异常样本的反向排序比例降至 86.0%，并降低 ToyCar、ToyCarEmu 源域正常样本的平均错误排序比例 3.55 和 2.37 个百分点。

## 改进和匹配对照

**频带融合。** 减小或增加频带权重，并对比线性 IQR 与经验分位数映射。限幅方案以 D5 为锚，在同一批正常验证录音估计两分支差值的绝对值 P80，再用 `tanh` 压缩异常大的差值。正向限幅方案只保留频带分支高于 D5 的差值。两者都采用同一条录音的两支分数。

**独立目标域近邻库。** 保留源域 3-NN，在少量目标域正常样本上单独取 1-NN 或 2-NN。目标域半径由该域留一近邻半径与源域典型半径各占一半得到。推理同时对两个正常库评分，取更符合正常的一个距离。对照包括调整密度指数、目标库容差和是否对融合限幅。这里使用训练域标签构建参考库。

针对 ToyCar 的多频带共同上移，追加公共分量消融。用正常验证集逐带做 IQR 标定，取一条录音的 8 带中位数为公共分量，最高两带均值减去该中位数为局部偏差。比较公共分量权重 0.35 和 0.75，以保留对宽频故障的灵敏度。两个权重与两种融合方式均在 Dev 比较，优胜组合单独锁定。

**谐波时序范式。** 把录音分成 12 个互不重叠的窗口。每窗在同步双麦克风的短时频谱上提取相对频谱包络、低频谐波显著度和峰均比，共 80 维。某频点的双通道相干性和远端功率占比共同决定最多 70% 的衰减。窗口独立计算，自回归可按时间顺序使用窗口。原始近端补丁库作为相干门控消融。

| 范式 | 模型 | 评分 |
|---|---|---|
| 自回归 | `HarmonicTrajectory-Coherent-CausalTransformer` | 下一窗口的因果预测误差 |
| 自监督 | `HarmonicTrajectory-Coherent-MaskedTCN-SSL` | 掩码窗口的恢复误差 |
| 无监督 | `HarmonicTrajectory-Coherent-PatchMemory`、`HarmonicTrajectory-Coherent-GaussianStates` | 局部正常近邻距离，或状态与转移代价 |
| 自编码器 | `HarmonicTrajectory-Coherent-BottleneckAE` | 12 维瓶颈恢复时频特征的残差 |
| 扩散 | `HarmonicTrajectory-Coherent-LatentDDPM`、`HarmonicTrajectory-Coherent-BlockDDPM` | 整段或相邻窗口加噪的预测误差 |

各范式用同一个正常训练划分、三种随机种子及相同的测试录音。比较每支独立分数，也比较加入原双分支融合后的表现。按 Dev Ω 预选限幅／权重、分域近邻和谐波混合三个对照组的优胜配置。模型状态按正常验证损失选择。自编码器部分曲线达到 240 轮仍有改善，追加 480 轮余弦退火，对照保留两套运行。归档保留每轮曲线与停止原因，实验过程在实时页可查。

## 锁定评估结果

表中 Ω 为三种子均值 ± 样本标准差，单位为 %。完整表按同一口径记录各比较分支。

| 方法 | Dev Ω | Eval Ω | Eval 目标域 AUC |
|---|---:|---:|---:|
| 原 `NA-BEATs-DomainContrastive-FrequencyKNN` | 63.82 ± 0.29 | 65.01 ± 0.34 | 64.24 |
| D5 域对比适配单支 | 61.47 ± 0.44 | **65.53 ± 0.66** | **69.01** |
| E6 频带 kNN 单支 | 63.09 ± 0.21 | 61.51 ± 0.16 | 56.50 |
| 分域 1-NN 单支 | 63.39 ± 0.23 | 61.91 ± 0.10 | 58.60 |
| 原双支，权重 1:1 | 63.74 ± 0.29 | 64.18 ± 0.16 | 61.94 |
| D5 + 分域 1-NN（`BalancedK1`） | 63.91 ± 0.31 | **65.08 ± 0.26** | 64.98 |
| D5 + 公共分量 0.35（`Common35-equal`） | **64.47 ± 0.66** | 64.03 ± 0.09 | 62.92 |
| 原双支 + 谐波自编码器 | 64.30 ± 0.26 | 64.41 ± 0.28 | 62.89 |
| 原双支 + 谐波自编码器 480 轮 | 64.29 ± 0.26 | 64.42 ± 0.28 | 62.88 |
| 谐波因果 Transformer | 52.29 ± 0.18 | 51.76 ± 0.26 | 50.43 |
| 谐波掩码 TCN 自监督 | 54.29 ± 0.33 | 50.86 ± 0.66 | 47.26 |
| 谐波相干补丁近邻库 | 52.46 ± 0.08 | 52.25 ± 0.03 | 51.52 |
| 谐波自编码器 480 轮 | 55.81 ± 0.47 | 53.53 ± 0.22 | 46.86 |
| 谐波潜空间 DDPM | 53.06 ± 0.22 | 53.94 ± 0.15 | 50.61 |

`BalancedK1` 的 Eval 源域 AUC、目标域 AUC、pAUC 分别为 69.80%、64.98%、61.06%。与原融合相比，目标域 AUC 提升 0.74 个百分点，Ω 提升 0.07 个百分点。Sander 的目标域 AUC 由 57.45% 提升到 60.24%，ToyDrone 由 59.43% 降到 58.74%，其余三个机型小幅提高。Ω 的配对重采样区间约为 [−0.51, +0.73] 个百分点，显示跨机型的收益仍不稳定。分域 1-NN 单支较原频带单支提高 0.40 个百分点 Ω 和 2.10 个百分点目标域 AUC。该改善在融合后收窄。D5 单支仍是 Eval 中最高的对照。

公共分量消融和谐波自编码器混合在 Dev 改善了 Ω，在 Eval 分别比原融合低 0.98、0.59 个百分点。480 轮自编码器的 21 条 Dev 曲线在第 119–408 轮早停，15 条 Eval 曲线在第 221–352 轮早停，最后十轮改善均未超过 0.2%。它的独立 Eval Ω 和 240 轮自编码器均为 53.53%，追加训练预算基本未改变排名。五类谐波方法中，潜空间 DDPM 在 Eval 的独立得分最高，为 53.94%。

## 复现与下载

在设置好实验根目录和环境的服务器上运行。配置在 `configs/studies/dcase2026-frequency-refinement.toml`。`dev`、`lock`、`eval` 可单独执行，`all` 按顺序完成。默认使用已有的 D5、E6 与原融合的三种子结果。

```bash
report="$ACOUSTIC_EXPERIMENT_HOME/reports/aaai-frequency-refinement"
PYTHONPATH=src python scripts/diagnose_frequency_fusion.py "$report" --split dev
PYTHONPATH=src python scripts/diagnose_frequency_bands.py "$report"
PYTHONPATH=src python scripts/frequency_refinement_study.py "$report" all --workers 4
PYTHONPATH=src python scripts/frequency_refinement_study.py "$report" followup --workers 2
PYTHONPATH=src python scripts/diagnose_frequency_fusion.py "$report" --split eval
PYTHONPATH=src python scripts/report_frequency_refinement.py "$report" --followup
```

配对区间以同一批机型和种子重采样后重新计算两方法的 Ω 差，报告 2.5% 和 97.5% 分位。机型数较少，区间用于显示变动范围。 [总体指标](http://10.206.58.217:13003/api/lab/frequency/comparison.csv) · [逐机型与种子](http://10.206.58.217:13003/api/lab/frequency/metrics-per-machine-and-seed.csv) · [配对差值](http://10.206.58.217:13003/api/lab/frequency/paired-deltas.csv) · [训练轮次](http://10.206.58.217:13003/api/lab/frequency/training-stopping.csv) · [Dev 逐带诊断](http://10.206.58.217:13003/api/lab/frequency/dev-bad-case-band-summary.csv)
