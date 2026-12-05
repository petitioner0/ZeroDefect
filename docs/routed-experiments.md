# 三模型训练实验

从仓库根目录运行。游戏版本固定为 v0.114.0，先按 [构建说明](../AGENTS.md) 准备本地游戏资源、Release 引擎和 PyTorch。

```powershell
# 只跑一轮、每组两局，验证本地入口
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/train_routed.py --config game-v0.114.0/python/routed-experiment.toml --group-size 2 --envs 2 --iterations 1 --output out/routed-smoke/latest.pt --log out/routed-smoke/metrics.jsonl

# 恢复，并额外跑一轮
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/train_routed.py --resume out/routed-smoke/latest.pt --iterations 1 --log out/routed-smoke/metrics.jsonl
```

### 建议初始配置

[routed-experiment.toml](../game-v0.114.0/python/routed-experiment.toml) 固定游戏版本、角色和随机种子，使用现有模型规模、4 个环境、K=16、每轮 1 组、0.25 ms 凑批、推理批上限 64、紧凑观测和 FP32。Combat、Resource 和 Map 的默认学习率均为 `3e-4`。每 5 轮对更新后发布的策略跑 8 局独立评估。启动短测可以用上面的 K=2 覆盖，评估周期由 `[evaluation]` 控制。

| TOML 段 | 配置 |
| --- | --- |
| `[game]` | `version`、`character`、`ascension`、`mode`。 |
| `[models.combat]`、`[models.resource]`、`[models.map]` | 模型规模，Map 的 `lookahead_depth`、`use_gnn` 与 `topology_cache_size`。`[models]` 的 `strategic_path_conditioning` 控制 Combat / Resource 的路线条件，也可分别覆盖。 |
| `[rollout]` | `envs`、`group_size`、`groups_per_iteration`、`infer_wait_ms`、`max_inference_batch`、`compact_observations`。 |
| `[ppo]` | 规划折扣 `gamma_plan=1`、规划 GAE `lambda_plan=1`，以及 `virtual_*` 和 `environment_*` 策略、价值损失权重，权重默认均为 1。 |
| `[ppo.defaults]`、`[ppo.combat]`、`[ppo.resource]`、`[ppo.map]` | 每个模型的 PPO 超参数，包括 `gamma_env` 和 `lambda_env`。旧键 `gamma` 和 `gae_lambda` 仍可读取。 |
| `[reward]`、`[sil]` | Alpha、可选二元切换阈值，Combat SIL 的 `enable`、回放容量、批大小与年龄。 |
| `[schedule]`、`[schedule.defaults]`、`[schedule.combat]` 等 | 自动调度暂停、Group 数上限和每个模型的 Plateau 指标与门槛。 |
| `[runtime]`、`[evaluation]` | 设备、BF16、线程、随机种子、保存间隔、独立评估间隔和固定的评估 Seed。 |

`[runtime] bf16 = true` 可用于 CPU 或支持原生 BF16 的 CUDA 设备。网络运算使用 autocast，行为对数概率、PPO 比率、KL、熵和价值损失在 FP32 中计算，权重和 Adam 状态保持 FP32。CUDA 下可按相同 Seed tape 测一组 `envs` 和凑批窗口，再根据每模型批大小、吞吐和峰值显存选配置。

### 学习率与断点

自动调度默认关闭。启用某个模型的 `schedule.<model>.enabled` 后，只观察该模型的 PPO 指标。默认观察有效样本足够时的 Value Explained Variance，达到 `patience` 才按 `factor` 衰减，并按 `rollout_growth` 增加下轮需要的完整 Group 数。多个模型同轮衰减时取最大的扩批因子一次。`max_groups_per_iteration` 限制自动扩批。全局胜率用于配置的 Rank-to-Win 切换，实际 Alpha 改变时会重置 Plateau 比较基线，并暂停配置的轮数。

恢复时可用 `--learning-rate combat=0.00015` 单独改学习率，用 `--groups-per-iteration` 改采样量，用 `--pause-auto-lr` 或 `--no-pause-auto-lr` 控制自动调度。`--iterations` 在恢复时表示额外轮数。检查点保存在训练轮边界，包含三套模型与 Adam、Map GNN 权重、有界压缩 SIL 回放、策略版本和优化步数、实际 Alpha、调度状态、交互计数、RNG 及展开后的配置。它校验游戏版本和词表，恢复当前策略后重新创建临时推理缓存。异步批次排列和硬件数值实现会影响跨设备的逐位复现。自回归 Map 模型和混合轨迹采用检查点格式 2，既有格式 1 检查点需要重新训练。

### 日志

JSONL 记录训练和评估交互量、每模型参数量、学习率、损失、KL、熵、裁剪比例、梯度范数和有效样本数。Explained Variance 比较采样时的旧 Value 与当前 GAE Return，Return 方差为零时记为空。评估用独立 Seed，记录真实终局胜率和楼层分布，未凑齐终局时不写胜率。GPU Hours 是 CUDA 轮次的运行时长，GPU 利用率字段是设备级采样，缺少 CUDA 或遥测依赖时为空。环境进程与 Python 的 CPU 时间、IPC 等待、Python 发包和解码、组批、前向与抽样耗时分别记录。

### 短时性能测试

```powershell
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/tools/bench_routed_rollout.py --envs 4 --wait-ms 0 0.25 1 --engine-timing
```

测试使用固定游戏 Seed 与策略 Seed、8 个完整 Defect 局和 16 维测试网络。计时从首次采样请求开始，进程创建与词表查询在计时之外。相同 FP32 轨迹包含 640 次环境决策。首次请求时其他进程可能仍在初始化。各轮的缓存和 JIT 热身状态会影响短测波动。

| 方案 | 决策/秒 | Combat 平均批大小 | Map 平均批大小 |
| --- | ---: | ---: | ---: |
| 改动前，4 环境，逐组等待 | 150 | 1.29 | 1.00 |
| 连续补槽和紧凑观测，4 环境，0 ms | 188 | 1.27 | 1.00 |
| 4 环境，0.25 ms | 250 | 2.13 | 1.19 |
| 4 环境，1 ms | 247 | 2.32 | 1.02 |
| Windows 就绪队列复测，4 环境，0.25 ms 首轮 | 165 | 2.02 | 1.07 |
| Windows 就绪队列复测，4 环境，0 ms 热身后 | 283 | 1.51 | 1.10 |
| Windows 就绪队列复测，4 环境，1 ms 热身后 | 241 | 2.28 | 1.19 |
| Windows 就绪队列复测，8 环境，0.25 ms 首轮 | 161 | 2.26 | 1.07 |

在 0.25 ms 档的一次热身后运行中，640 步的 Python 解码约 0.067 秒，前向与返回分数约 1.51 秒，等待回包与凑批约 0.71 秒，总耗时 2.56 秒。最终四环境复测中，Python 写请求共约 0.026–0.031 秒，C# 每进程的平均步进约 2.13–2.52 ms、观测构建约 0.66–0.81 ms、序列化约 0.024–0.039 ms、写管道及等待读端约 0.51–0.68 ms。每轮收到 9.19 MB 帧，同种子 DAG 在四环境冷轮复用了 42 次。短测的主要成本来自模型前向和环境推进。八环境把 Combat 最大批推至 7，首轮吞吐与四环境首轮接近。本机优先从四环境开始，CPU 也可比较 0 ms 档以降低等待。

紧凑观测保留原始可见字段，用 NumPy 视图读取等长路径，节省候选补零和代表路径对象。Rollout 与 SIL 共享采样帧，各自记录估计字节数。SIL 以容量和最大年龄控制常驻记录数，并在检查点对帧数组压缩。一轮 CPU BF16 短测里的 124 条回放帧估计占 1.80 MB 原始帧字节，检查点中的压缩数组为 0.145 MB。该比值只比较观测数组，模型、优化器和回放元数据另计。

测试主机的 PyTorch 为 CPU 构建。CPU 上用开启 GNN 与战略路径的 BF16 模型完成了 152 步采样和三套 PPO 更新。另一场命令行短测从第 1 轮检查点恢复到第 2 轮，训练交互累计从 262 增至 539，并完成两局独立真实评估。恢复后从已存的 SIL 回放抽样，Combat 的学习率降到 `1.5e-4`，下轮 Group 数从 2 增到 4。集成测试用同一组轨迹验证了恢复前后的下一轮权重、PPO 与 SIL 指标逐项一致。CUDA BF16、GPU 实际利用率及更大规模吞吐仍需在支持 CUDA 的环境中实测。吞吐与胜率结论限于这批短测。
