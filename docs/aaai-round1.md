# DCASE 2026 第一轮对照与消融

输入是近端和远端麦克风同步采集的机器声。用每个新机型和 section 提供的正常训练录音拟合模型，输出每段测试录音的连续异常分数。训练内的验证样本按音频片段留出，用于选择训练轮次和校准融合分数。开发集用于比较候选方案。首次评估和追加的检查点对照都在启动前保存候选配置和当时的开发集汇总。官方 Ω 是各机型源域 AUC、目标域 AUC 与 pAUC（最大假阳性率 0.1）的调和平均。[DCASE 2026 Task 2](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)。

## 实验方法

| 方法 | 对照变量 |
| --- | --- |
| 正常样本参考库 | 按域正常原型、局部密度归一化、收缩协方差与 PCA 残差 |
| 频带与时间池化 | NA-BEATs 的频带分数和时间偏差加权，比较均值、RDP4、RDP8 及密度评分 |
| 掩蔽频带预测 | 掩蔽输入频带，由剩余频带重建被遮挡的正常表征 |
| 低秩条件适配器 | 从源域正常样本发现伪条件，以分类和几何约束学习低秩残差，再做按域频带原型评分 |
| 冻结基础模型 | 用同一类 kNN 或原型评分比较原有的 NA-BEATs、NA-EAT、NA-Dasheng 与新增的 SSLAM、AudioMosaic |
| 分数融合 | 用正常验证集的分位数缩放分数，对照等权与基于验证分数相对离散程度的权重 |
| 多检查点对照 | 使用作者公开的三个 NA-BEATs 检查点，复用频带评分和 RDP4 对照不同检查点及分数融合 |

SSLAM 使用 ICLR 2025 作者权重，AudioMosaic 使用 ICML 2026 作者权重。两者都冻结编码器，用本项目的后端评分。MERL 榜首系统采用有判别式微调的 NA-BEATs 和 BEAM/RDP 后端，其数字为公开参照。[SSLAM](https://proceedings.iclr.cc/paper_files/paper/2025/hash/38d800138804d1904be33b5bfe229030-Abstract-Conference.html) · [SSLAM 权重](https://huggingface.co/ta012/SSLAM_pretrain) · [AudioMosaic](https://proceedings.mlr.press/v306/huang26bf.html) · [AudioMosaic 权重](https://huggingface.co/hanxunh/AudioMosaic-vit-b16-pretrained) · [MERL 论文](https://www.merl.com/publications/docs/TR2026-165.pdf) · [MERL 权重](https://github.com/merlresearch/noise-aware-audio-ssl/releases/tag/v1.0.1)。

## 结果

共完成 Dev 28 个方案、84 次运行和 Eval 18 个方案、54 次运行。每个方案使用 42、13711 和 2026 三个随机种子。Dev 的三次失败尝试也保存在各自的运行目录。用 DCASE 官方 Eval 标签和域标注独立重算了 54 次运行的指标，逐次与保存值一致。

| 方法 | Dev Ω (%) | Eval Ω (%) |
| --- | ---: | ---: |
| NA-BEATs 均值池化 + kNN | 57.91 ± 0.05 | 56.40 ± 0.19 |
| NA-BEATs + 频带分数，RDP4 | 62.70 ± 0.62 | 59.32 ± 0.16 |
| NA-BEATs + 频带分数，RDP4，检查点 1 | **63.59 ± 0.37** | 59.75 ± 0.23 |
| 三检查点等权融合 | 63.41 ± 0.58 | 59.45 ± 0.07 |
| 三检查点按正常验证分数融合 | 63.44 ± 0.59 | 59.45 ± 0.08 |
| NA-BEATs、NA-Dasheng 和 NA-EAT 按正常验证分数融合 | 63.34 ± 0.55 | 58.21 ± 0.24 |
| NA-BEATs + 低秩条件适配器 | 59.35 ± 0.50 | **60.39 ± 0.33** |
| SSLAM + 原型 | 57.69 ± 0.61 | 55.59 ± 0.17 |
| AudioMosaic + 原型 | 58.59 ± 0.29 | 54.97 ± 0.43 |
| NA-BEATs + 掩蔽频带预测 | 53.04 ± 0.19 | 48.17 ± 0.22 |

低秩适配器的 Eval Ω 比本机 AE-MSE 的 58.96% 高 1.43 个百分点，比官方榜单中的 AE-MSE 高 0.59 个百分点，距 MERL 榜首的 70.24% 仍差 9.85 个百分点。相对同骨干的均值池化 + kNN，适配器的 Eval 目标域 AUC 从 49.25% 升至 62.04%，源域 AUC 从 66.94% 降至 62.34%。Dev 排名在 Eval 上发生了变化，因此所有冻结候选都保留在导出表中。[DCASE 2026 榜单](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results)。

## 复现实验

先按 [README](../README.md) 设置数据、权重缓存及实验目录。服务器命令如下，单方法命令会完成训练、正常验证与测试。实验矩阵会复用已完成的同名同种子运行。

```bash
export PYTHONPATH="$PWD/src"
python="$ACOUSTIC_EXPERIMENT_HOME/nassl-env/bin/python"
"$python" -m acoustic_recognition.experiment run \
  configs/experiments/dcase2026-na-beats-condition-adapter.toml --split dev --seed 42
"$python" scripts/run_aaai_study.py configs/studies/dcase2026-round1.toml
"$python" scripts/run_aaai_study.py configs/studies/dcase2026-teachers.toml
```

逐次记录保存在 `$ACOUSTIC_RUN_ROOT/dcase2026/<split>/`。每次运行写入配置、阶段事件、逐条测试分数和逐机型指标。适配器与掩蔽模型额外写入逐轮训练及正常验证损失。融合记录成员运行及校准权重。实验默认复用基础模型权重和特征缓存，运行中间权重按需保存。

`$ACOUSTIC_EXPERIMENT_HOME/reports/aaai-round1/` 保留两次冻结的配置、启动前的 Dev 汇总、最终 Dev 与 Eval 的四种指标表，以及 Eval 官方指标复算明细 `official-metric-comparison.csv`。

论文表默认按当前划分的首次记录开始时间升序显示，包含有记录的失败尝试，时区为北京时间。运行时间按成功种子的端到端耗时汇总，包含实际执行的特征提取、拟合、验证和评分。融合计入所有成员运行及融合步骤，缓存状态和并发会影响耗时。缺少原始时间记录的历史行用横线表示。[服务器论文对比表](http://10.206.58.217:13003/#paper)。
