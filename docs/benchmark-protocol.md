# 数据与实验协议

## 任务

正常样本充足的源域和样本稀少的目标域之间存在工况、录音位置和背景噪声变化。训练时输入某机型、某 section 的正常 PCM WAV。推理时输入同一机型/section 的单段录音，输出一个越高越异常的分数。测试域和故障标签只用于算指标。DCASE 2026 的核心问题是额外的远端噪声参照能否提高新机型和低误报区域的检测能力。

| 数据 | 论文用途 | 公开下载 |
|---|---|---|
| DCASE 2026 Task 2 | 主实验。7 个开发机型用于选方案，5 个独立评估机型。训练与测试共 14,400 段双通道录音，已在服务器。 | [开发](https://zenodo.org/records/19336329) · [评估机型训练](https://zenodo.org/records/20151556) · [评估测试](https://zenodo.org/records/20437238) |
| DCASE 2025 Task 2 | 单通道 first-shot 对照。7 个开发机型，8 个独立评估机型。 | [开发](https://zenodo.org/records/15097779) · [评估机型训练](https://zenodo.org/records/15392814) · [评估测试](https://zenodo.org/records/15519362) |
| MIMII-DUE | 跨工况补充。已使用公开开发集 5 个机型的 15 个 section。 | [Zenodo](https://zenodo.org/records/4740355) |
| 原始 MIMII、ToyADMOS | 备用。服务器已有归档，主实验可以使用上面三套数据。 | [MIMII](https://zenodo.org/records/3384388) · [ToyADMOS](https://zenodo.org/records/3351307) |

仓库根目录下可执行 `python scripts/prepare_dcase.py 2025 --root /mnt/disk_2T/wangji` 下载并解包官方文件。2026 使用同一命令将年份改为 `2026`。保留各年份的独立目录。MIMII-DUE 使用开发压缩包，解包至 `MIMII-DUE/audio/<压缩包名去掉后缀>/`。

## 怎样对照

1. 每个数据集和 dev/eval 各自训练。训练内部按正常 WAV 文件和 source/target 分层留出 10%，再提取特征。评估机型只用该机型的官方额外正常训练集拟合。使用锁定的方案在官方测试录音上评分。
2. DCASE 按机型和 section 报告 source AUC、target AUC、总体 pAUC（最大 FPR 0.1），以及跨 section、机型和三项指标的调和均值 Ω。分别比较 dev 和 eval。DCASE 域 AUC 使用该域正常样本与所有异常样本。MIMII-DUE 按各域独立的正常、异常样本算域 AUC，调和均值为本项目补充指标。见[2026 Task 2 指标](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)和[2025 官方评估器](https://github.com/nttcslab/dcase2025_task2_evaluator)。
3. 固定 `42`、`13711`、`2026` 三个下游拟合种子，报告均值及标准差，并保留逐机型结果。作者预训练检查点的种子与本项目的拟合种子分别记录。大模型比较固定池化、距离和划分，并标明外部预训练数据。DCASE 挑战规则下的资格需要按论文所用资源分别核对。
4. 保留官方 Dense AE 的 MSE 和 selective Mahalanobis 两条对照。项目内轻量方法是 log-Mel+kNN 和 log-Mel+Dense AE。双通道消融固定 kNN，对照近端、远端、两路特征拼接和近远端特征差值。用开发集选择后续方案，最终论文评估表使用固定方案生成。

## 近期论文、榜单与代码

| 工作 | 实验设置和用途 | 论文与代码 |
|---|---|---|
| Fujimura 等，DCASE Workshop 2026，MERL | NA-SSL 用远端录音参照去除近端噪声，测试 BEATs、EAT、Dasheng 三种骨干。挑战第一名完整集成在 eval 的 Ω 为 **70.24%**，还用了属性或伪标签微调、分数重标定及多模型融合。仓库接入作者公布的 NA-BEATs、NA-EAT、NA-Dasheng 单骨干检查点，使用统一均值池化和 kNN。 | [工作坊论文](https://www.merl.com/publications/TR2026-165) · [挑战技术报告](https://www.merl.com/publications/TR2026-100) · [作者代码与权重](https://github.com/merlresearch/noise-aware-audio-ssl) · [榜单](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results) |
| Wang，DCASE 2026 UniS | BEATs 和 EAT 微调，远端录音增强、kNN 打分、融合。作者代码已下载到服务器 `upstream/unis-dcase2026-task2`。仓库要求提供两套最终权重和两套骨干权重，完整复现待补。EAT 原始论文发表于 IJCAI 2024。 | [挑战报告与榜单](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results#WangUniS2026) · [提交代码](https://github.com/outman-goutian/dcase2026_task2) · [IJCAI 论文](https://ijcai.org/proceedings/2024/421) |
| Wu 等，Interspeech 2025，Bosch/NYU | 冻结 AST，从时频 patch 向少量正常参照计算差异。实验强调极少正常样本、域迁移及定位能力。适合用来设计 1/5/10-shot 和 patch 对照。 | [会议论文](https://www.isca-archive.org/interspeech_2025/wu25b_interspeech.html) |
| Wang 等，ICASSP 2026 | 通过域适配预训练表征和层次聚类构造伪属性，随后微调，在 DCASE 2025 比较。适合检查伪属性相比冻结表征是否有净收益。 | [IEEE 论文](https://ieeexplore.ieee.org/abstract/document/11464413) |
| Wilkinghoff 等，EUSIPCO 2026 | 对照测试阶段有无机型 ID 的检测性能。可用于设计单独的未知机型 ID 实验。本项目以机型和 section 路由到正常参照集合。 | [会议论文索引](https://eurasip.org/Proceedings/Eusipco/Eusipco2026/HTML/session-index/index.html) · [预印本](https://arxiv.org/abs/2602.16253) |
| Fujimura 等，IWAENC 2026，MERL | NABEATs 对近端与噪声参照做交叉注意力或 FiLM 融合。作者发布了不同融合结构和仅含噪输入的 D-BEATs，可继续分离噪声参照和架构的影响。 | [会议日程](https://iwaenc2026.org/program/day_4.html) · [代码和权重](https://www.merl.com/research/downloads/NABEATs) |
| DCASE 2026 官方 AE | 官方榜单的 eval Ω 是 MSE **59.80%**、selective Mahalanobis **54.76%**。官方数字和本机重跑数据各自报告。 | [榜单基线](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results#DCASE2026baseline2026) |

## 工程审查

旧项目具备数据扫描、官方 AE、可视化和服务器监控，但旧对照脚本将数据、网络、训练、评分和画图放在同一文件。历史 ResNet 把 dev 与 eval 的机型合并训练，并把余弦原型评分标为 MAHALA。旧官方 AE 的验证按窗口留出，训练和验证可能来自同一 WAV。这些历史结果留在旧面板，论文对照使用新流程和明确的数据边界。

模型、配置和数据协议现可独立扩展，服务器运行记录与 GitHub 源代码分开保存。项目自有代码的开源许可证尚待仓库所有者选定。第三方代码和权重沿用作者许可。AAAI-27 主赛道完整论文已于 2026 年 7 月 28 日 AoE 截止，面向下一届应以发布后的 CFP 为准。匿名审稿版单独准备，在补充材料中提供实验配置、运行命令及可复现性清单。见 [AAAI-27 CFP](https://aaai.org/conference/aaai/aaai-27/main-technical-track-call/)和[投稿规范](https://aaai.org/conference/aaai/aaai-27/submission-instructions/)。
