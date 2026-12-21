# Combat + Resource 训练与评估

Combat g1 负责战斗内决策。Resource g3 负责地图移动及其余战斗外决策，使用当前幕的公开 DAG 与实际候选。两者在同 Seed 组内采样，用同一个终局结果构造各自的 PPO 更新。 [架构](architecture.md) · [训练历史](training-history.md) · [历史三模型实验](routed-experiments.md)

## 配置

使用 `game-v0.114.0/python/routed-experiment.toml` 作为模板。模型默认值来自 `sts2rl/entity_models.toml`，可通过实验 TOML 的 `[models.combat]` 和 `[models.resource]` 覆盖。Resource 默认 Transformer 隐藏宽度 384、层数 6、Attention 头数 8、FFN 宽度 1536。地图 GNN 宽度 128，候选评分头及 Critic 的中间层均为 384。

在 `[reward]` 中设置 Alpha 和门槛。`max_act2_boss_remaining_hp_ratio = 0.5` 表示达到第二幕 Boss 开场总血量的 50% 或更低，或通关第二幕。同楼层的 Boss 战败按已记录的剩余血量比例排名，未达门槛时终局奖励为 −1。其余 PPO、GAE、SIL 和组采样配置沿用现有实验值。`[runtime]` 或 `--bf16` 可启用 BF16 前向。

## 迁移和恢复

以下命令使用工作区的 30M 存档举例。迁移打开 schema 3 源检查点，输出到一个尚未存在的文件。把目标放在新实验目录可直接续训并从该目录开始记录最佳检查点和快照。

```powershell
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/migrate_routed_checkpoint.py --source out/checkpoints/remote-fallback.pt --output out/dual-resource-g3-30m/latest.pt
```

迁移按名称复制 Combat g1 的有效参数和 Adam 槽，保留策略版本、Adam 累计步数与学习率。路径位置参数被移除，Token 类型嵌入及相应 Adam 矩的末尾路径行被丢弃。旧 Combat SIL 回放清空。Resource g3 从默认容量和指定的初始化 Seed 开始，版本、Adam 和训练样本计数从零开始。

新 schema 4 检查点保存原累计轮次、训练交互、评估交互、Boss 门槛及 PPO 配置。`training_source` 保存源路径、SHA-256、旧模型快照的版本与步数和 Resource 初始化 Seed。旧模型的诊断报告和待处理评估从新实验进度清空，新的最佳成绩从双模型评估计算。

新实验可用 `--config` 和 `--initialize-only` 写入初始检查点。恢复时，`--iterations` 指定要追加的轮数，`--target-training-steps` 则指定累计环境交互目标。默认继续检查点内的配置。

```powershell
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/train_routed.py --resume out/dual-resource-g3-30m/latest.pt --iterations 10
```

## 评估与产物

训练中的例行评估由 `evaluation.every_iterations` 或 `evaluation.every_training_steps` 触发，局数用 `evaluation.episodes` 配置。它与独立评估共用指标入口，包含终局、死亡楼层和已记录的第二幕 Boss 血量。快照、备份和报告目录见实验 TOML。外部 GPU 训练的百万步快照回传沿用现有工具。 [快照回传操作](routed-experiments.md#远端检查点回传)

```powershell
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/evaluate_routed.py --checkpoint out/dual-resource-g3-30m/latest.pt --output out/dual-resource-g3-30m/evaluation.json --device cpu --episodes 8
```
