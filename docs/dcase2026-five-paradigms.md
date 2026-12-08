# DCASE 2026 前五个机器状态范式

实现范围为附件中按顺序列出的预测式自监督、条件扩散、音频语言、主动感知和因果解耦。使用当前服务器的 DCASE 2026 数据、冻结 BEATs 及 CLAP 检查点，沿用正常片段分层留出、Dev 选参和 Eval 机型分离评估。各模型单独评分，再与已有 D5 域对比和 E6 频带支路比较融合。实验范围和计算资源由 `configs/studies/dcase2026-five-paradigms.toml` 明确记录。

## 基础结构与优化策略

| 编号 | 基础结构 | 第一轮优化 | Dev 反馈后的进一步比较 |
|---|---|---|---|
| P1 预测式自监督 | 冻结 BEATs，将近／远端各自切成八个不重叠窗。双流 GRU 用过去预测下一窗的两个声学表征 | 预测未来 2 或 3 个窗口，综合近端与远端预测误差 | 扩宽上下文到 192 维并降低学习率 |
| P2 历史条件扩散 | 低维 BEATs 的正常未来窗口加噪，历史双通道 GRU 为条件，学习预测噪声 | 八步 DDIM 从独立噪声生成未来特征，三次生成均值残差，另比较按生成方差校正 | 将潜空间从 64 维降到 32 维并降低学习率 |
| P3 音频语言 | CLAP 音频编码器与原模型文本编码器比较四条正常、四条异常声学假设 | 正常验证集校准辅助语义证据，或用文本相似度分布蒸馏轻量音频适配器 | 降低语义权重并继续比较正常参考与学生模型 |
| P4 主动声学感知 | 固定查询四个近端窗口，与正常窗口库比较 | 用正常留一误差训练效用回归策略，自适应选择窗口／麦克风，比较四次和八次查询 | 取消远端效用的折减，检查双通道选择是否有用 |
| P5 因果解耦 | 双通道 BEATs 分别映射到机器、环境、运行条件支路，联合恢复声学表征，以机器状态的正常参考距离评分 | 对同一录音添加共享有色噪声，两个麦克风增益不同。机器状态加入一致性、协方差和防坍塌约束，比较约束强度 1 和 3 | 比较较弱的 0.3 一致性约束，保留有用的工况变化 |

BEATs 分别处理每个独立窗口，P1 与 P2 的历史结束在待预测窗口之前。P2 生成时只给历史状态和随机噪声。噪声预测残差与生成残差分别记录，分数表示预测偏差。CLAP 文本假设可在服务器权重目录的 `clap/semantic-prompts.json` 查看。文本假设和其相似度提供辅助证据。 [BEATs](https://github.com/microsoft/unilm/tree/master/beats) · [CLAP](https://github.com/LAION-AI/CLAP) · [UD-ASD](https://arxiv.org/abs/2607.12576)

另复用相同 CLAP 特征的纯正常原型 `clap-prototype`，以及此前 BEATs 近端因果预测和冻结窗口原型的三种子结果。语义模块的增益需同时对照纯正常原型，避免把加入正常记忆库带来的变化全归因于文本知识。

P4 使用冻结表征的前 16 维做扫描，以离线缓存支持窗口距离查询。预算为四次／八次距离查询，模型仅对选中的窗口执行完整的正常库距离计算。当前离线实验证据对应评分计算预算。端到端 BEATs 编码仍已对整段录音完成。P5 的干预是在固定原始录音上添加独立随机噪声，近／远端幅度分别为近端原始 RMS 的 0.2 和 0.4。原始录音的设备与工况保持固定。实际录音混合了设备和噪声，潜在分支的因果含义需结合这种受控干预的实验结果解释。

## 优化与停止条件

三个种子为 42、13711 和 2026。神经模型上限 240 轮，至少 40 轮，正常验证损失在 28 轮内没有超过 0.2% 的相对改善时早停，选择验证损失最低的一轮评分。每类先完成基础版和两项策略对照，再根据 Dev Ω 的优胜结构追加一项参数／策略细化。细化版本若到上限时最后十轮仍有超过 0.2% 的改善，则追加独立命名的 480 轮运行。基础和细化运行均保留。

每类在 Dev 比较加入已有 NA-BEATs 双支路的两种权重，锁定后再运行 Eval。第二轮细化也先保存 Dev 选择文件，再做 Eval。最终比较限定于这里列出的策略和预算。该流程可以确定这些候选中的优胜配置，无法证明任意结构和超参数下的全局最优。

每次运行通过既有训练入口保存 `config.json`、`run.json`、`split_manifest.csv`、`validation_scores.csv`、`predictions.csv`、`metrics.csv` 和 `summary.json`，神经模型另存逐轮 `history.csv`。全部成功结果自动进入论文表。失败运行保留错误记录，重试建立新的运行目录。权重按默认策略在当前运行中使用，公共预训练模型共用缓存。

## 服务器复现

运行前按 README 设置数据根目录、实验目录、特征缓存、基础模型根目录和 Python 环境。

```bash
report="$ACOUSTIC_EXPERIMENT_HOME/reports/aaai-five-paradigms"
PYTHONPATH=src python scripts/prepare_semantic_prompts.py
PYTHONPATH=src python scripts/five_paradigm_study.py "$report" all --workers 4
PYTHONPATH=src python scripts/refine_five_paradigms.py "$report" --workers 3
PYTHONPATH=src python scripts/report_five_paradigms.py "$report"
```

`frozen-eval.json` 保存首轮 Dev 选择，`refinement-design.json` 保存细化方案，`refinement-frozen-eval.json` 保存细化后选择。汇总记录逐机型和种子的指标、停止轮次及配对差值。 [论文表](http://10.206.58.217:13003/#paper) · [完整结果](http://10.206.58.217:13003/api/lab/five/comparison.csv) · [基础与优化对照](http://10.206.58.217:13003/api/lab/five/optimization.csv) · [训练轮次](http://10.206.58.217:13003/api/lab/five/training-stopping.csv)
