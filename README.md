# 机器声异常检测

研究问题是如何仅用正常录音，在新机型和跨域噪声下识别机器运行异常。输入是一段机器 WAV 及其机型、section，输出是每段录音的连续异常分数。DCASE 2026 使用近端和远端麦克风，DCASE 2025 为单通道对照，MIMII-DUE 用于补充跨域实验。见[数据、实验协议与文献](docs/benchmark-protocol.md)。

## 服务器运行

在项目克隆目录中，使用已有 PyTorch/CUDA 环境。训练、测试、模型下载和特征提取都在服务器执行。

```bash
cd /home/wangji/acoustic-recognition
source /home/wangji/miniconda3/etc/profile.d/conda.sh
conda activate /home/wangji/wangji/envs/torch
python -m pip install -e '.[experiment,dashboard]'

export ACOUSTIC_DATA_ROOT=/mnt/disk_2T/wangji
export ACOUSTIC_EXPERIMENT_HOME=/mnt/disk_2T/wangji/experiments/acoustic-recognition
export ACOUSTIC_RUN_ROOT="$ACOUSTIC_EXPERIMENT_HOME/runs"
export ACOUSTIC_FEATURE_CACHE="$ACOUSTIC_EXPERIMENT_HOME/features"
export TORCH_HOME="$ACOUSTIC_EXPERIMENT_HOME/weights"
export NASSL_CACHE_DIR="$TORCH_HOME/nassl"
export HF_HOME="$TORCH_HOME/huggingface"

acoustic-exp run configs/experiments/dcase2026-dense-ae.toml --seed 42
acoustic-exp run configs/experiments/dcase2026-knn-difference.toml --seed 42
acoustic-exp run configs/experiments/dcase2026-knn-near.toml --split eval --seed 42
acoustic-exp report
```

普通运行完成训练和测试后直接记录指标。用 `--keep-checkpoints` 额外保存权重。需要分开运行时，先使用 `acoustic-exp run CONFIG --train-only`，再执行 `acoustic-exp test RUN_DIR`。两种用法都记录逐条分数。

### 大模型

Dasheng 采用作者发布的基础模型。MERL 的 NA-BEATs、NA-EAT、NA-Dasheng 采用相同的均值池化和 kNN 后端，便于比较表征。可在服务器现有的独立 `$ACOUSTIC_EXPERIMENT_HOME/nassl-env` 执行。

```bash
python -m pip install -e '.[dasheng]'
acoustic-exp run configs/experiments/dcase2026-dasheng.toml

export PYTHONPATH="$PWD/src"
"$ACOUSTIC_EXPERIMENT_HOME/nassl-env/bin/python" -m acoustic_recognition.experiment \
  run configs/experiments/dcase2026-nabeats.toml
```

把配置换成 `dcase2026-naeat.toml` 或 `dcase2026-nadasheng.toml` 可运行其他作者检查点。新部署可以用 `python -m venv --system-site-packages nassl-env` 建环境，再用该解释器执行 `pip install git+https://github.com/merlresearch/noise-aware-audio-ssl.git`。预训练权重按骨干共用一份缓存。见[作者实现与预训练模型](https://github.com/merlresearch/noise-aware-audio-ssl/releases/tag/v1.0.1)。

## 代码与产物

| 路径 | 职责 |
|---|---|
| `src/acoustic_recognition/benchmark_data.py`、`features.py` | 读取公开划分、提取音频表征 |
| `src/acoustic_recognition/models/`、`training.py` | 模型定义、正常样本拟合 |
| `src/acoustic_recognition/validation.py`、`evaluation.py` | 音频片段级验证留出、测试打分和指标 |
| `configs/experiments/` | 可复用的基线、对比和消融配置 |
| `reference-repos/dcase-official-baseline/` | DCASE 官方参考实现及其原许可 |
| `scripts/web_server.py` | 端口 13003 的监控和实验结果页面 |

每次运行写入 `runs/<dataset>/<split>/<UTC时间>_<experiment>_s<seed>/`，保留 `config.json`、`run.json`、`split_manifest.csv`、`predictions.csv`、`metrics.csv` 和 `summary.json`。神经训练另外保存 `history.csv`。改模型、前端、训练划分或者超参数时，在配置中用新的 `experiment` 标识并写 `note`。修改音频文件或特征提取实现后，使用新的特征缓存目录。重跑会新增运行目录，汇总采用同一配置名和种子的最新成功结果，并给出均值和样本标准差。

[实验台首页](http://10.206.58.217:13003/)每两秒读取运行事件和已写入的指标。实时区可切换训练与验证曲线及回放 GPU 采样。完成评估的运行自动进入论文对比表，按范式分组并直接显示所选范围内的全部结果。旧控制页在[原监控](http://10.206.58.217:13003/legacy)，原汇总页在[历史结果入口](http://10.206.58.217:13003/research)。

运行目录中的 `events.jsonl` 保留训练特征、拟合、正常验证、测试评分、机型评估及结束事件。`progress.json` 保存当前阶段。冻结编码器和 kNN 记录实际的特征和验证过程，神经模型额外写入逐轮训练、验证损失。旧 ResNet 的共享损失曲线及两套机型指标在历史记录中可查阅。

在其他机器部署时，以相同的 `ACOUSTIC_RUN_ROOT` 启动服务和 GPU 采样器。GPU 采样器只需启动一个实例。

```bash
python scripts/lab_gpu.py "$ACOUSTIC_EXPERIMENT_HOME/logs/gpu" &
PYTHONPATH="$PWD/src" python scripts/web_server.py --host 0.0.0.0 --port 13003
```

[NoiseRef-AE 方法与实测消融](docs/noise-reference.md)。

[DCASE 2026 第一轮基础模型对照、消融与独立评估](docs/aaai-round1.md)。

[DCASE 2026 E0–E7 与六个研究方向](docs/dcase2026-six-directions.md)。

[公开音频骨干对照和时序模型训练预算](docs/dcase2026-public-models.md)。

[DCASE 2026 时序范式、输入输出和锁定评估](docs/dcase2026-temporal-paradigms.md)。

[DCASE 2026 频带融合改进、错误样本与谐波时序实验](docs/dcase2026-frequency-refinement.md)。

[DCASE 2026 前五个机器状态范式、基础版与优化实验](docs/dcase2026-five-paradigms.md)。

[DCASE 2026 表征能力、训练工况与错误样本消融](docs/dcase2026-recording-density.md)。

[历史官方 AE、训练监控与声学分析说明](docs/legacy-monitor.md)。
