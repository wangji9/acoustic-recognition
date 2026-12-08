# 声学识别

项目位于 `/home/wangji/acoustic-recognition`，当前提供数据下载、校验、解包和 WAV 读取。数据配置在 `configs/datasets.toml`，保留原始采样率、声道顺序和 PCM 类型。需要迁移数据根目录时可设置 `ACOUSTIC_DATA_ROOT`。

## Conda

服务器已验证的解释器为 `/home/wangji/wangji/envs/torch/bin/python`。在远程 IDE 中用 **Python: Select Interpreter** 选择这个路径。Python 3.12、PyTorch 和 torchaudio 2.11.0+cu128，CUDA 运行时 12.8。

```bash
source /home/wangji/miniconda3/etc/profile.d/conda.sh
conda activate /home/wangji/wangji/envs/torch
cd /home/wangji/acoustic-recognition
./scripts/acoustic --help
```

## 数据

以下目录均在 `/mnt/disk_2T/wangji` 下。压缩包和 Zenodo 文件清单位于各数据集的 `archives/`，解包后的 WAV 位于 `audio/`。DCASE 的音频按 `dev/`、`additional_train/`、`eval/` 分目录存放。

| 数据目录 | 读取键 | 来源 |
|---|---|---|
| `MIMII` | `mimii` | [Zenodo 3384388](https://zenodo.org/records/3384388) |
| `MIMII-DUE` | `mimii_due` | [Zenodo 4740355](https://zenodo.org/records/4740355) |
| `ToyADMOS` | `toyadmos` | [Zenodo 3351307](https://zenodo.org/records/3351307) |
| `DCASE2026-Task2` | `dcase2026_task2` | [DCASE 2026 Task 2](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) |

`reference-repos/` 存放 ToyADMOS 示例代码、DCASE 提交代码和 NXP eIQ Model Zoo。DCASE 官方竞赛限制了 ToyADMOS、MIMII 和 MIMII DUE 等外部训练数据的使用。各数据集的用途以来源中的许可和规则为准。

```bash
./scripts/acoustic dcase2026_task2
# 也可以用 --file 指定数据集 audio/ 下的相对路径
tail -n 15 logs/DCASE2026-Task2.log logs/DCASE2026-Task2.prepare.log
```

下载使用断点续传，核对 Zenodo 文件大小和校验值后移除 `.part` 后缀。解包日志出现 `READY` 表示该数据集所有归档已到齐并解包。失败后可重新执行对应数据集的准备任务，例如：

```bash
nohup bash scripts/prepare_dataset.sh MIMII-DUE >> logs/MIMII-DUE.prepare.log 2>&1 < /dev/null &
```

ToyADMOS 分卷解包使用项目 `.tools/` 下的 7-Zip。重建工具目录时可在 `.tools/` 中用 `apt-get download 7zip` 和 `dpkg-deb -x 7zip_*.deb 7zip` 解出 Ubuntu 软件包。

## DCASE 2026 Task 2 官方 baseline

官方参考实现位于 `reference-repos/dcase-official-baseline`，使用 v5.3.0（`f44242e`）。该版本支持 2026 开发集和评估集。服务器使用现有 `torch` Conda 环境，已补齐 `librosa` 和 `fasteners`。仓库内的 `datasets/__init__.py` 避免与环境中同名的第三方包冲突。 文件重命名工具仅在直接运行时切换工作目录，使 baseline 从工程的运行目录读取配置和写入结果。 箱线图使用当前 Matplotlib 支持的参数名。

```bash
source /home/wangji/miniconda3/etc/profile.d/conda.sh
conda activate /home/wangji/wangji/envs/torch
cd /home/wangji/acoustic-recognition
python scripts/run_dcase_baseline.py --epochs 1
```

脚本等待 DCASE 数据准备完成，核对 17 个 Zenodo ZIP 及解包后的样本数量，通过符号链接读取数据盘。它在开发集上训练并测试，在补充训练集上训练后对评估集打分，两种打分模式为 MSE 和 Selective Mahalanobis。模型、日志和 CSV 保存在 `artifacts/dcase-baseline/epochs-1/`。以上命令用于端到端验证。如需按官方配置训练，去掉 `--epochs 1`，默认 100 轮。


### 训练路径与命令

官方默认 100 轮训练：

```bash
cd /home/wangji/acoustic-recognition
/home/wangji/wangji/envs/torch/bin/python -u scripts/run_dcase_baseline.py --epochs 100 --jobs 4
```

模型权重：`artifacts/dcase-baseline/epochs-100/models/saved_model/baseline/`；检查点：同级 `models/checkpoint/baseline/`；逐轮 loss 和训练曲线：同级 `logs/baseline/`；评分 CSV：同级 `results/`；每台机器运行日志：同级 `machine-logs/`；总调度日志：`logs/dcase-baseline-epochs-100.log`。

```bash
# 查看总调度日志
tail -f /home/wangji/acoustic-recognition/logs/dcase-baseline-epochs-100.log
# 查看逐轮训练进度
tail -f /home/wangji/acoustic-recognition/artifacts/dcase-baseline/epochs-100/machine-logs/dev-ToyCarEmu.log
```

2026-11-12 已完成 1 轮端到端验证：12 个模型、24 份评分 CSV，每份 200 个唯一且有限的分数。1 轮仅验证流程，100 轮用于完整训练。官方 2026 baseline 使用左声道 channel 0；`--mono False` 保留此选择，不混合左右声道。环境版本和兼容补丁分别记录于运行目录下 `reproduction-environment.json` 和 `baseline-compatibility.patch`。

### 实时可视化与指标导出

生成当前 100 轮训练的可视化快照：

```bash
cd /home/wangji/acoustic-recognition
/home/wangji/wangji/envs/torch/bin/python scripts/visualize_dcase_training.py --epochs 100
```

持续刷新（每 180 秒更新一次，12 个模型全部完成后自动退出）：

```bash
/home/wangji/wangji/envs/torch/bin/python -u scripts/visualize_dcase_training.py --epochs 100 --watch --interval 180
```

页面为 `artifacts/dcase-baseline/epochs-100/visualizations/index.html`，支持自动刷新。该目录还导出：

- `losses.csv`：每个模型的逐轮 loss、验证 loss、重建 loss 及 source/target 重建 loss。
- `metrics.csv`：已完成且通过校验的模型在 MSE、Selective Mahalanobis 两种评分下的 AUC、pAUC、precision、recall 和 F1。
- `performance.csv`：GPU 利用率、显存、功率、训练进程数量、进程启动以来平均 CPU 使用率及内存。
- `snapshot.json`：刷新时间、各模型进度、运行状态、指标、资源快照和校验警告。
- `loss-overview.png`、`loss-overview-detail.png`、`loss-*.png`：总览、略去首轮的细节图及各模型 loss 曲线。
- `metrics-completed.png`、`scores-*.png`、`roc-*.png`：已完成模型的指标对比、分数分布及 ROC 曲线。

指标仅纳入具有完成标记、目标轮数一致、模型与 checkpoint 权重一致、评分文件完整且通过数值校验的结果；尚未全部完成时，页面及 JSON 明确标记为部分结果。100 轮页面不会混入 1 轮验证结果。Source/target AUC 分别使用该域正常样本及全部异常样本，pAUC 的最大 FPR 为 0.1；precision、recall、F1 使用 baseline 已保存的判定。可视化不会读取或修改训练中的权重，也不会修改 WAV。

同一输出目录只能有一个持续监视进程；已有监视进程时，训练结束后的一次性可视化调用会由该监视进程继续发布快照。


### 训练速度与保存频率

当前正式任务以 `--jobs 4` 并行训练四种机器，每个模型仍使用官方 batch256、FP32、Adam 和原学习率。`--jobs` 表示独立模型的并发数量，不是四张显卡。当前任务已在后台运行，请先检查进程，避免重复启动。

训练循环关闭梯度异常检测和静态画图；每轮只追加 loss CSV，默认每 10 轮、最终轮及协方差计算结束后原子保存模型和 checkpoint。MSE Gamma 分布只在最后训练轮拟合，评分方式不变。可视化由独立监控每 180 秒读取日志更新，完成设备的图表没有数据变化时复用。需要排查梯度问题时可设置 `ACOUSTIC_DETECT_ANOMALY=1`；需要修改检查点频率时可设置正整数 `ACOUSTIC_CHECKPOINT_EVERY`。从最近一次保存点恢复时，超出该保存点的 loss 行会截断并重新训练。

```bash
# 确认现有任务与 GPU 使用情况
ps -eo pid,ppid,etime,args | grep -E 'run_dcase_baseline|train.py' | grep -v grep
watch -n 1 nvidia-smi
# 查看每轮真实耗时与是否保存检查点
grep 'EPOCH_TIMING' artifacts/dcase-baseline/epochs-100/machine-logs/*.log | tail -n 12
```

服务器页面只监听本机。电脑上建立 SSH 转发后，可在浏览器打开 `http://127.0.0.1:18765/`：

```bash
ssh -o ServerAliveInterval=30 -L 127.0.0.1:18765:127.0.0.1:18765 -N wangji@10.206.58.217
```

HTTP 服务命令（已运行时不要重复启动）：

```bash
/home/wangji/wangji/envs/torch/bin/python -m http.server 18765 --bind 127.0.0.1 --directory /home/wangji/acoustic-recognition/artifacts/dcase-baseline/epochs-100/visualizations
```

批量供数优化会在后续启动的训练进程中生效，保留原始采样顺序、数据类型和 batch 参数；可用 `ACOUSTIC_VECTOR_COLLATE=0` 回退原逐样本供数。已在运行的四个进程继续使用各自已加载的代码，不额外重启。

### 数据集数量、训练/验证用途与可视化

数据集报告位于 `artifacts/dcase-baseline/epochs-100/dataset-visualizations/index.html`，已通过训练页面的“数据集统计”入口提供。建立已有 SSH 转发后可打开 `http://127.0.0.1:18765/dataset/`。统计使用 CPU 读取目录、官方标签映射、WAV 文件头以及缓存形状元数据，不停止或修改训练。

14,400 条 WAV 包含 12,000 条正常训练池音频和 2,400 条测试音频；测试中 1,200 正常、1,200 异常。训练池共 3,865,000 个滑窗特征，实际训练 3,478,500、验证 386,500。当前 baseline 使用 `seed=13711`、`validation_split=0.1` 在特征窗口层面划分，12,000 条训练池音频每条都同时贡献训练与验证窗口。因此训练与验证不能再按 WAV 数相加，也不能写成 900/100 或 10800/1200 条独立音频。

`manifest.csv` 给出全部 WAV 的路径、原始分组、机器、域、正常/异常标签及标签来源；`wav-split-membership.csv` 给出每条训练池 WAV 实际贡献的训练/验证窗口数及 `both` 用途。`feature-splits.csv` 给出各模型训练/验证窗口数；`wav-headers.csv` 给出时长、采样率和声道。划分按照 baseline 代码、缓存形状及固定种子重建，未读取运行中进程内存，checkpoint 本身不存 split 索引。评估集标签采用官方发布的文件名映射，不修改原始 WAV。

重新生成统计与图表：

```bash
cd /home/wangji/acoustic-recognition
/home/wangji/wangji/envs/torch/bin/python scripts/summarize_dcase_inventory.py
/home/wangji/wangji/envs/torch/bin/python scripts/summarize_dcase_audio_headers.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/wangji/wangji/envs/torch/bin/python artifacts/dcase-baseline/epochs-100/dataset-visualizations/audit_feature_splits.py
/home/wangji/wangji/envs/torch/bin/python scripts/visualize_dcase_dataset.py
```

四组用途按两条流程理解：开发阶段使用 `dev_train` 训练对应 7 类机器，并在 `dev_test` 上比较方案和开发集分数；方案固定后使用 `additional_train` 训练评估阶段的 5 类机器，在 `eval_test` 上做最终测试和跑分。训练时的 `val_loss` 来自各自训练池内部留出的 10% 特征窗口。开发集与评估集结果分别汇总，避免把已用于选方案的结果当成最终独立评估。

### 正常/异常声音信号对照

页面为 `artifacts/dcase-baseline/epochs-100/acoustic-visualizations/index.html`，已通过训练页面入口及 `http://127.0.0.1:18765/acoustics/` 提供。每类从同一source域、同section、同文件名工况属性的测试音频中按固定文件名顺序选正常/异常各一条，共12对24条；不按模型分数筛选。

每类图包含原始波形、Welch功率谱密度、STFT时频PSD和128带log-Mel。保留原采样率和左声道channel0，未逐条归一化；正常/异常采用相同幅值范围和时频色标。数字幅度相对PCM满量程，不是标定声压级。MATLAB风格蓝橙配色、Arial和boxed axes由Python生成，时频色图使用viridis；每类提供PNG300dpi、PDF、SVG、NPZ及MAT源数据。`acoustic-comparisons.zip`包含页面、原音频样本、图表和源数据，可下载解压后离线打开；MAT数据可在MATLAB中读取。

```bash
cd /home/wangji/acoustic-recognition
/home/wangji/wangji/envs/torch/bin/python scripts/select_dcase_audio_pairs.py
/home/wangji/wangji/envs/torch/bin/python scripts/visualize_dcase_acoustics.py
/home/wangji/wangji/envs/torch/bin/python scripts/report_dcase_acoustics.py
```

这些图用于描述样本信号结构，单对样本不用于证明总体模型效果。模型表现采用完成训练后独立测试集上的AUC/pAUC等指标。`visualizations/metrics-guide.html`解释source/target和11项指标。


## Official metric tables (2026-11-12)

The 100-epoch results are separated by development/evaluation, MSE/MAHALA, and source/target. The dashboard offers per-machine rows, Harmonic mean rows and official-score aggregates. Display units are percent; exported CSVs distinguish raw 0..1 from percent. The source/target official-style tables both reuse the overall pAUC; domain-only pAUC is supplementary.

Metrics page: `artifacts/dcase-baseline/epochs-100/visualizations/metrics-official.html`. Aggregates: `visualizations/official-score-summary{,-percent}.csv`; domain rows: `visualizations/metrics-by-domain{,-percent}.csv`.

An unmodified official evaluator run at commit `f6a94a2b5e614a9626c9d1ccff6df0705e6aaa75` independently matched 132 compared evaluation values (max absolute difference 2.220446049250313e-16). Evidence: `artifacts/dcase-baseline/epochs-100/official-evaluator-audit/comparison.json`, `comparison.csv` and `stdout.log`. Evaluation official scores: MSE 58.96355459759492%; MAHALA 54.78005250051227%. These values describe this run; they are not the published baseline numbers.
