# DCASE 2026 E0–E7 与六个研究方向

输入是 DCASE 2026 Task 2 的同步近端、远端机器录音。每个新机型用官方提供的正常录音建立参考，输出每段测试 WAV 的一个异常分数。预训练单通道对照默认取近端。E4 用同一个冻结 BEATs 编码两个通道，E5–E7 用噪声感知编码器处理成对录音。Dev 用于选择配置。Eval 的测试标签只用于计算结果。 [DCASE 2026 Task 2 协议](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)

## 编号实验

| 编号 | 实现 | Dev 选择变量 |
| --- | --- | --- |
| E0 | DCASE 官方近端 Log-Mel AE，MSE | 归档的官方 100 轮运行 |
| E1 | 近端 Log-Mel 收缩 Mahalanobis | 源域先验强度 |
| E2 | 冻结近端 BEATs + 欧氏距离 kNN | 邻居数 |
| E3 | 同一冻结 BEATs + 局部密度 kNN | 邻居数、密度强度及 PCA 白化维度 |
| E4 | 双通道冻结 BEATs + 欧氏距离 kNN | 加和或拼接、邻居数 |
| E5 | 双通道 NA-BEATs + 欧氏距离 kNN | 邻居数 |
| E6 | NA-BEATs 频带正常参考库 | 频带与时序池化、邻居数及密度强度 |
| E7 | 全局、时间片段和频带分数融合 | P95、Z-score、IQR 与连续分位数校准，分支权重及时序 patch 控制 |

E0 复用官方训练脚本产物，原始验证划分按官方实现。其余编号方法在每个 section 对正常录音按域和片段留出 10%，用固定的 42、13711、2026 三个随机种子。新模型以正常验证损失选择每个种子的检查点。选参先比较 Dev Ω 均值，再比较 pAUC。表中整段 AUC 是各机型全域 AUC 的调和平均。官方 Ω 是源域 AUC、目标域 AUC 和 pAUC 在所有机型上的调和平均。 [官方实现与评估定义](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)

## 六个方向的可复用实现

| 方向 | 对照与优化 |
| --- | --- |
| D1 特征提取 | Log-Mel、BEATs、EAT、M2D、CLAP 同评分器对照。BEATs 比较中间层、末层统计池化和跨层拼接 |
| D2 双通道与噪声抑制 | 波形谱减、Wiener 增益及 GCC-PHAT 延迟对齐加权。特征级比较两路加和、拼接和 Far 条件门控。门控用正常特征合成噪声，原近端表征为重建代理目标 |
| D3 正常分布 | 欧氏 kNN、球面局部密度 kNN、收缩 Mahalanobis、PCA 白化和对角 GMM |
| D4 局部时频 | 全局表征、6 个连续片段、24 个时序 token、频带参考库。比较均值、最大值、最高四分之一均值以及相对偏差加权 |
| D5 自监督与域泛化 | 掩蔽时序或频带预测、正常片段替换判别、低秩条件适配。另在冻结 NA-BEATs 上比较对比损失和源目标域对齐强度 |
| D6 分数校准 | 用正常留出分数拟合每个机型的尺度。比较四种归一化、等权与预设权重。校准阶段读取不含测试标签的正常分数 |

双通道门控和对比适配器记录每一轮训练与正常验证损失。对比模型首轮达到 140 轮时仍有改进，后续候选统一使用最多 240 轮、余弦学习率、24 轮耐心值。到达上限的运行保留停止原因和最后十轮相对变化，便于区分预算停止与验证早停。冻结骨干和统计参考库记录特征提取、拟合和验证过程。

## 实测结果

| 编号 | Dev Ω (%) | Eval Ω (%) | Eval 目标域 AUC (%) | Eval pAUC (%) |
| --- | ---: | ---: | ---: | ---: |
| E0 | 56.79 | 58.96 | 55.04 | 56.22 |
| E1 | 55.31 ± 0.06 | 55.52 ± 0.08 | 49.70 | 54.66 |
| E2 | 58.74 ± 0.35 | 55.06 ± 0.12 | 48.61 | 54.06 |
| E3 | 58.10 ± 0.31 | 55.46 ± 0.30 | 48.86 | 54.37 |
| E4 | 56.21 ± 0.21 | 54.00 ± 0.16 | 47.28 | 54.00 |
| E5 | 60.69 ± 0.48 | 58.05 ± 0.20 | 52.77 | 56.50 |
| E6 | 63.09 ± 0.21 | **61.51 ± 0.16** | **56.50** | 58.95 |
| E7 | **63.68 ± 0.38** | 60.63 ± 0.13 | 55.14 | **58.98** |

D5 的 NA-BEATs 频带对比适配在全研究中取得最高 Eval Ω，达到 **65.53 ± 0.66%**。目标域 AUC 为 **69.01 ± 0.62%**，源域 AUC 为 67.21 ± 1.12%，pAUC 为 60.93 ± 0.36%。它比 E0 高 6.56 个百分点，距公开榜首 70.24% 差 4.71 个百分点。其 Dev 机型与种子共 21 条曲线，最佳验证轮次中位数为 229，最后十轮相对改进全部低于 0.2%。[DCASE 2026 官方榜单](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results)

E6 使用 RDP4、逐频带 k=3 和 0.75 的密度校正。E7 纳入全局 kNN、六片段参考库、E6 频带分支和一个额外的 NA-BEATs 检查点，采用正常验证 IQR 校准。E7 在 Dev 的 Ω 最高，Eval 的 pAUC 比 E6 高约 0.03 个百分点。E6 的 Eval Ω 高出 0.88 个百分点。

## 查看与复现

[服务器论文对比表](http://10.206.58.217:13003/#paper)的实验范围可切换为 E0–E7。服务器目录 `$ACOUSTIC_EXPERIMENT_HOME/reports/aaai-six-directions/` 保留 Dev 快照、冻结配置、校准网格、逐机型结果和输入输出核对表。每个运行独立保存配置、阶段事件、验证分数、逐段测试分数和指标。模型权重按需保存。

在服务器按 [README](../README.md) 配好数据目录和预训练权重后，可运行单个候选，也可生成并运行冻结的 Eval 矩阵。

```bash
export PYTHONPATH="$PWD/src"
report="$ACOUSTIC_EXPERIMENT_HOME/reports/aaai-six-directions"
python -m acoustic_recognition.experiment run configs/experiments/dcase2026-E6-rdp4-k3-s75.toml --split dev --seed 42
python scripts/six_direction_study.py fusion "$report"
python scripts/six_direction_study.py freeze "$report"
python scripts/run_aaai_study.py "$report/frozen-eval.toml"
python scripts/report_six_directions.py "$report" \
  --official artifacts/dcase-baseline/epochs-100/visualizations/metrics.csv
```

融合筛选需要各输入分支的三个 Dev 种子。生成冻结矩阵前先完成 `configs/experiments/dcase2026-E[1-6]-*.toml` 和 `configs/experiments/dcase2026-D[1-5]-*.toml` 的 Dev 候选。
