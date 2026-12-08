# DCASE 2026 正常性迁移与官方评估

| 发布版本 | 机型 | 文件用途 |
|---|---|---|
| [Dev](https://zenodo.org/records/19336329) | ToyCar、ToyCarEmu、bearingEmu、fan、gearboxEmu、sliderEmu、valveEmu | 每类 990 条源域正常训练音频、10 条目标域正常训练音频、100 条正常和 100 条异常开发测试音频。ToyCar 使用 R2。 |
| [Additional Training](https://zenodo.org/records/20151556) | BlowerDustCollector、Sander、SewingMachine、ToothBrush、ToyDrone | 每类 990 条源域正常和 10 条目标域正常音频。用于新机型拟合及正常验证。 |
| [Eval](https://zenodo.org/records/20437238) | 同 Additional Training | 每类 200 条双通道测试音频，共 1,000 条。域和异常标签在评分阶段从官方映射读取。 |

Source 和 Target 表示设备工况或环境条件。Dev 和 Eval 表示实验阶段。标准分机型实验从每类 1,000 条正常训练录音中留出 99 条源域和 1 条目标域正常做验证。剩余 891 条源域和 9 条目标域正常用于拟合。推理对同一机型的全部 200 条测试录音使用同一拟合模型。官方测试标签在评分之后使用。

源域 AUC 使用源域正常与全部异常，目标域 AUC 使用目标域正常与全部异常。pAUC 使用全部测试记录，最大 FPR 为 0.1。单机型 AUC 是两域 AUC 的调和平均。官方 Ω 是所有机型的源域 AUC、目标域 AUC 和 pAUC 的调和平均。各种子单独计算，再报告平均与样本标准差。[官方协议](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)

## 已冻结方法的正式结果

Dev 选出的 R6-NormalStability-CyclicStereo 保持分支和权重 6:3:3:1，通过三个种子在新机型的正常录音上重新拟合。官方 Eval 源域 AUC 为 69.86%，目标域 AUC 为 62.34%，pAUC 为 60.07%，Ω 为 **63.82% ± 0.09%**。Dev Ω 单独报告为 65.15%。

## 通用正常性研究

G1 固定 BEATs，比较 kNN、Mahalanobis、全局变化方向、局部位置、局部切空间和关系。G2 在 DCASE 2026 Dev 源域正常录音上训练轻量时序模型，用独立设备组的正常数据验证。共享状态和采集因素使用独立分支。训练目标包含方差、协方差、重构、状态敏感性与局部变化预测。时序邻接与同步视图构成关系图，重排正常片段产生结构违反的代理监督。

G3 测试 DCASE 2026 目标工况与远端麦克风、DCASE 2025、MIMII DUE、CWRU 加速度和 SMD 遥测。通用部分在各数据来源使用相同的时序 token 接口。音频额外比较冻结 BEATs 的 48 维投影。CWRU 按负载和传感器各自报告，支持、校准和测试使用不重叠的正常连续区段。SMD 以非重叠的 128 点窗口做检测，窗口内任一异常点即为异常窗口。

正常样本预算使用 0、5、20 和全量。样本预算以内划分支持与校准。支持参与原型适配，校准用于估计尾部罕见度。协变量加权依据少量正常支持估计权重，出现强分布偏移时应查看实测 FPR 和校准误差。固定 BEATs 的几何方法在官方 Eval 的 20 条正常预算下得到 **52.10% Ω**，全量预算为 51.99%。这些 GNL 分数与 R6 固定配方分别报告。

## 全模型复测与论文表格

复测清单由已完成的 DCASE 2026 Dev 模型和种子产生。只有配置一致且覆盖全部 1,000 条官方测试录音的已有 Eval 运行纳入复测结果。其余使用归档 Dev 配方，在 Additional Training 的正常录音上拟合。组合方法等待同种子分支完成。四项已归档的历史合训、历史复现和官方 AE 放在合并表底部，保留原协议。

论文三线表对每个模型使用一行。Eval 和 Dev 的机型、AUC、pAUC 和 Ω 在同一张表分组显示。分域视图提供源域 AUC、目标域 AUC 与合并 pAUC。补充指标使用正常验证分数 P95 作为机型级阈值，无法恢复阈值的分数留空。CSV 提供独立 Dev/Eval 文件和合并宽表。LaTeX 需要 booktabs、longtable 和 pdflscape。

在服务器上使用 scripts/dcase2026_official_eval.py 评分冻结方案。scripts/replay_official_eval.py 的 cache、cpu、gpu、fusion 阶段依次准备特征、补跑模型与复算融合。report 阶段重新汇总已完成结果。将服务器报告目录 reports/aaai-official-replay 传作第一个参数。

[VACE](https://arxiv.org/abs/2605.23504) · [TimeRCD](https://proceedings.mlr.press/v306/lan26b.html) · [自适应 conformal 评分](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f54c9fc57aa6e1c72400cc127917fcf8-Abstract-Conference.html) · [MIMII DUE](https://zenodo.org/records/4740355) · [CWRU](https://engineering.case.edu/bearingdatacenter/download-data-file) · [SMD](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset)
