# 三模型训练实验

从仓库根目录运行。游戏版本固定为 v0.114.0，先按 [构建说明](../AGENTS.md) 准备本地游戏资源、Release 引擎和 PyTorch。

新训练默认使用 `cuda:0`。在 CPU 上启动时可传 `--device cpu`。从旧检查点恢复时沿用保存的设备配置，可传 `--device cuda:0` 将原先的 CPU 训练切到 GPU。

```powershell
# 只跑一轮一组、每组两局，验证本地入口
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/train_routed.py --config game-v0.114.0/python/routed-experiment.toml --groups-per-iteration 1 --group-size 2 --envs 2 --iterations 1 --checkpoint-dir out/routed-smoke --log out/routed-smoke/metrics.jsonl

# 恢复并切换到 A10，额外跑一轮
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/train_routed.py --resume out/routed-smoke/latest.pt --ascension 10 --iterations 1 --log out/routed-smoke/metrics.jsonl
```

恢复或迁移检查点时，`--ascension` 可覆盖在线训练难度，省略时沿用存档值。新难度会写入后续检查点。快照评估和 Map 离线采样优先使用 `evaluation.ascension`，可用 `--evaluation-ascension` 覆盖。评估难度为空时跟随训练难度。

用 `--target-training-steps 1000000` 替换 `--iterations`，可按累计真实训练交互步数停止。达到目标的当轮仍会采完全部组，完成 PPO 更新并保存检查点。恢复时沿用已累计的训练步数，评估交互单独计数。

用 `--initialize-only --resume <源检查点> --checkpoint-dir <新目录> --resource-only --reinitialize-resource` 可在 CPU 上从头初始化 Resource，继承 Combat 和 Map，保存为新目录的 `initial.pt`。这一模式直接从仓库词表验证检查点，跳过游戏采样与 PPO。后续从该文件恢复时沿用保存的训练配置，轮次存档写入 `latest.pt`。

### Map g2 初始化与独立训练

格式 2 的 Map g1 检查点只用于显式迁移。以下命令以原始 27M 备份为输入，使用独立的新目录。第一条只初始化和保存，不运行环境。第二条手动采样新对局并离线训练 Map。第三条恢复联合更新。

```powershell
$train = 'game-v0.114.0/python/train_routed.py'
.\.venv\Scripts\python.exe -X utf8 -I $train --resume out/checkpoints/remote-fallback.pt --reinitialize-map --initialize-only --checkpoint-dir out/g2
.\.venv\Scripts\python.exe -X utf8 -I $train --resume out/g2/initial.pt --map-offline --log out/g2/metrics.jsonl
.\.venv\Scripts\python.exe -X utf8 -I $train --resume out/g2/latest.pt --joint --no-freeze-map --iterations 1 --log out/g2/metrics.jsonl
```

`--reinitialize-map` 继承 Combat 和 Resource 模型、Adam、采样版本、随机数与调度状态，保留累计真实交互和轮次。Map 重置为版本 0、Adam 0 步、0 个监督样本。旧策略的待评估状态、最近评估与最佳胜率基线清空。初始化时可用 `--map-config <TOML>` 单独覆盖 `[models.map]` 和 `[map_training]`。普通恢复使用格式 3。读取早期 g2 存档时保留模型、Adam 和累计训练样本数，丢弃旧 Map 回放数据。

`--freeze-map` 冻结 Map 的在线和离线更新，仍提供路径。`--no-freeze-map` 解冻。`--map-only` 冻结 Combat、Resource 及 SIL，`--joint` 解除两个 PPO 模型的冻结。冻结状态随存档恢复。`--learning-rate map=0.0001` 可独立设置 Map Adam 学习率，Map 不参与 PPO Plateau 调度。

### 在线批次与每百万步离线训练

1. 每轮默认采 4 组 × 16 局。Combat 和 Resource 照常更新。Map 仅使用这 64 局采用的计划，随机打乱并遍历一次，保留末尾不足 64 个计划的小批。
2. 当轮跨过 `checkpoint.snapshot_interval_steps`（默认 1,000,000）时，先保存 `snapshots/snapshot-<阈值>.pt` 与 `latest.pt`。快照含三模型、各自的 Adam 和待评估标记。以实际轮末交互数为准。
3. 冻结三模型，按评估难度默认采 1,500 局。每次离线训练都重新生成批次种子，分别为每局分配游戏种子和策略种子，不消耗在线采样的随机数流。写入 `evaluations/evaluation-<阈值>.json`，最佳模型及里程碑使用本次参评权重。与其他评估周期重合时只采一次。
4. 收齐真实终局后，把同一批被采用的计划交给 Map 单独监督训练。默认遍历一遍。这批对局只计一次评估交互，不增加在线步数、PPO 轮数或 SIL 年龄。逐局汇总指标，Map 临时数据在本次离线阶段结束后释放。
5. 用更新后的 Map 写入 `latest.pt`，继续在线联合训练。原始整数 M 快照不覆盖。从该快照或离线处理未完成的 `latest.pt` 恢复会重新抽取种子、采样整批对局并执行离线更新。已完成的 `latest.pt` 从下一轮继续。训练目标刚好落在快照边界时，先完成离线阶段再退出。

`--map-offline` 重新采样并完成一次评估和 Map 更新后退出。此时传入的 `--map-offline-episodes N` 只改变本次局数。在线模式下该参数设置后续每次离线采样局数。`--map-offline-epochs N` 设置同一批数据的遍历轮数。`--no-map-offline-after-snapshot` 可关闭快照触发的联合评估和离线训练，单独配置的普通评估仍执行。`--freeze-map` 跳过 Map 更新，评估沿用 `evaluation.seed`。

报告里的 `sampling_seed` 是本批实际使用的种子，逐局明细保留 `seed` 和 `policy_seed`。要重建该批种子列表，使用离线更新前的快照运行 `evaluate_routed.py`，传入 `--seed <sampling_seed> --episodes <requested>`，其中 `requested` 为原报告的局数。

### 百万步离线训练的损失观察

每次快照默认采 1,500 局，同时用于评估与训练。所有采用的计划一起打乱，每个计划默认训练一次。每 100 次 Map 更新汇总已有的小批训练损失，按计划数加权。各预测头分别按窗口内有效样本数统计掩码 BCE。观察不引入额外对局、验证集或网络前向。

连续 3 个完整窗口没有刷新最低训练损失时，记录首次饱和。降幅须超过 0.000001，以过滤浮点误差。`saturation.onset` 为先前最低点，`saturation.confirmed` 为确认点，均保存本批及累计的计划数和优化器步数。饱和不会触发早停或调整学习率。若后续损失再创新低，`best` 继续更新。未满 100 步的末尾窗口只记录损失。全程未检测到饱和则记 `status=not_reached` 和 `saturation=null`。

曲线在每个窗口结束后写入 `evaluations/map-training-loss-<阈值>.json`，训练结束后同时保存在 `metrics.jsonl` 的 `map_offline.training_curve`。

### 随机选路冷启动

从上文迁移得到的 `initial.pt` 开始，在 A10 冻结 Combat 和 Resource，先随机选路采 10,000 局，再用这批对局训练 Map。训练后单独用 Map g2 评估 200 局。

```powershell
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/train_routed.py --resume out/g2/initial.pt --map-only --map-offline --random-map --map-offline-episodes 10000 --ascension 10 --evaluation-ascension 10 --log out/g2/metrics.jsonl
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/evaluate_routed.py --checkpoint out/g2/latest.pt --ascension 10 --episodes 200 --seed (Get-Random) --output out/g2/evaluations/a10-after-200.json
```

`--random-map` 仅用于手动离线采样。每次移动和先古前规划都从能到达幕末的合法后继中逐跳均匀抽样，跳过 Map 网络与 MCTS。完整计划仍传给 Combat 和 Resource，移动时只执行首跳。未到真实终局的尝试单列在 `incomplete_attempts`，最多补采三轮。若仍未收齐整批则中止更新。

`evaluations/map-offline-v0.json` 同时记录训练前的随机选路基线。该基线不计入最佳模型或里程碑，也不计算路径预测误差。恢复联合训练时从 `latest.pt` 启动并传入 `--joint`。

### 建议初始配置

默认每轮采样 4 个不同的游戏 Seed，每个 Seed 采满 16 条完整轨迹。所有轨迹共用采样环境池，环境完成一局后继续领取下一局。每组单独计算终局排名，随后合并 64 条轨迹执行一轮 PPO 更新。`envs` 独立控制并行环境数，默认值为 4。

示例配置固定游戏版本、角色和在线训练种子，使用现有模型规模、0.25 ms 凑批、推理批上限 64、紧凑观测和 FP32。Combat 和 Resource 的默认学习率为 `3e-4`，Map 为 `1e-4`。示例在 A0 训练，每百万步的评估与 Map 离线采样使用 A10。恢复已有检查点沿用其评估难度。 [routed-experiment.toml](../game-v0.114.0/python/routed-experiment.toml)

| TOML 段 | 配置 |
| --- | --- |
| `[game]` | `version`、`character`、`ascension`、`mode`。 |
| `[models.combat]`、`[models.resource]`、`[models.map]` | 模型规模，Map 的 `search_budget`（每决策最多 64 条完整路径）、`search_batch_size`（每环境每轮 16 条）、`path_batch_size`（合批前向上限 512）、`exploration`（UCT 系数）、`objective`（默认 `remaining_mean` 等权平均剩余目标，旧存档的 `current_act` 自动迁移，`victory` 只用胜率）与 `topology_cache_size`。`[models]` 的 `strategic_path_conditioning` 控制 Combat / Resource 的路线条件，也可分别覆盖。 |
| `[rollout]` | `envs`、`group_size`、`groups_per_iteration`、`infer_wait_ms`、`max_inference_batch`、`compact_observations`。 |
| `[map_training]` | `learning_rate`、`batch_size`（每小批计划数）、`offline_after_snapshot`、`offline_episodes`、`offline_epochs`、`max_grad_norm`、`frozen`、`move_discount`（其他模型折叠地图移动时的折扣）。 |
| `[ppo]` | `environment_policy_loss_weight` 与 `environment_value_loss_weight`，默认均为 1。 |
| `[ppo.defaults]`、`[ppo.combat]`、`[ppo.resource]` | Combat 和 Resource 的 PPO 参数，包括 `gamma_env` 和 `lambda_env`。 |
| `[reward]`、`[sil]` | Alpha、可选二元切换阈值，Combat SIL 的 `enable`、回放容量、批大小、年龄与清空间隔。 |
| `[schedule]`、`[schedule.defaults]`、`[schedule.combat]` 等 | 自动调度暂停、Group 数上限和每个模型的 Plateau 指标与门槛。 |
| `[runtime]`、`[evaluation]` | 设备、BF16、线程、随机种子，以及独立评估的难度、间隔、局数和固定 Seed。 |
| `[checkpoint]` | 保存根目录、各类检查点路径、归档周期与能力门槛。 |

三模型默认使用 FP32。恢复以 BF16 保存的检查点时，传 `--no-bf16` 可切回 FP32。显式启用 BF16 时，三模型的采样、评估、PPO、Map 监督更新和 Combat SIL 前向使用 autocast，行为对数概率、PPO 比率、KL、熵、价值损失、权重和 Adam 状态使用 FP32。启用 BF16 的 CUDA 设备需要支持原生 BF16。

`--map-rollout-device cpu` 将 Map 的冻结采样策略放在 CPU。Combat、Resource 的 PPO 更新和 Map 的监督更新继续使用 `[runtime] device`。也可在 TOML 中设置 `map_rollout_device`。

`--map-cuda-graphs` 为 CUDA 上的 Map 采样按路径批大小和长度分桶，启用 Path Transformer 的固定形状回放。主机端按真实节点前缀执行 UCT，GPU 对不同环境的完整路径合批评分。可用 `--no-map-cuda-graphs` 覆盖检查点中的设置。

`[rollout] card_reward_pick_to_skip_probability` 默认为 `0`。冻结 Resource 时可将它设为正数。在卡牌奖励页面，Resource 抽中某张牌且有合法的 `ALT:SKIP` 时，采样器按此概率改为执行跳过。训练和定期评估均记录可改写的抓牌次数和实际强制跳过次数。

冻结 Resource 时也可配置 `[rollout] card_reward_pick_to_skip_choices = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]`。列表启用后，训练每个 Group 开局等概率抽一档，组内各局全程共用该概率。独立评估的每局按其策略种子抽一档，局内沿用。训练日志记录每个 Group 的档位，评估明细记录每局的档位。

`[reward] require_act1_clear = true` 为第一幕设置奖励门槛。引擎终局已进入第二幕或已通关时使用原奖励，第一幕战败的终局奖励固定为 `-1`。

`[reward] min_act2_combat_wins = 3` 要求第二幕赢满三场战斗，低于该门槛的终局奖励固定为 `-1`。Combat SIL 的 `[sil] reset_interval_steps` 默认为 `1_000_000`。累计真实训练交互跨过整百万的轮次完成更新后，清空回放缓冲区和回放额度，保留 Adam 状态。

### 学习率与断点

自动调度默认关闭。启用 Combat 或 Resource 的 `schedule.<model>.enabled` 后，只观察该模型的 PPO 指标。默认观察有效样本足够时的 Value Explained Variance，达到 `patience` 才按 `factor` 衰减，并按 `rollout_growth` 增加下轮需要的完整 Group 数。多个模型同轮衰减时取最大的扩批因子一次。`max_groups_per_iteration` 限制自动扩批。全局胜率用于配置的 Rank-to-Win 切换，实际 Alpha 改变时会重置 Plateau 比较基线，并暂停配置的轮数。

恢复时沿用检查点中的组数和组大小。每组已有 16 局的旧检查点可用 `--groups-per-iteration 4` 切到每轮 64 局。可用 `--learning-rate combat=0.00015` 单独改学习率，用 `--pause-auto-lr` 或 `--no-pause-auto-lr` 控制自动调度。`--iterations` 在恢复时表示额外轮数。检查点保存在训练轮边界，包含三套模型与 Adam、Map GNN 权重、有界压缩 SIL 回放、策略版本和优化步数、实际 Alpha、调度状态、交互计数、RNG 及展开后的配置。它校验游戏版本和词表，恢复当前策略后重新创建临时推理缓存。异步批次排列和硬件数值实现会影响跨设备的逐位复现。Map 仅保存训练计数，不跨轮保留样本。

### 检查点保存路径

在 TOML 的 `[checkpoint]` 里配置保存位置。`directory` 相对启动目录，其他相对路径以 `directory` 为基准，也可分别填绝对路径。为不同实验使用各自的保存目录。

```toml
[checkpoint]
directory = "out/routed"
latest_path = "latest.pt"
backup_dir = "backups"
snapshot_dir = "snapshots"
best_dir = "."
milestone_dir = "milestones"
```

`--checkpoint-dir` 可覆盖根目录。`--output` 可单独指定当前检查点文件，未设置根目录时也用它的父目录作为保存根目录。恢复时沿用检查点记录的路径，支持从任意一份归档恢复并继续更新 `latest.pt`。旧格式 2 文件缺少路径配置时，默认沿用 `--resume` 的文件路径。若从旧归档开始新实验，可用 `--checkpoint-dir` 指向新目录。

| 文件 | 保存时机 | 保留 |
| --- | --- | --- |
| `latest.pt` | 每轮在线更新后保存。离线阶段成功后写入更新后的 Map 和已完成标记。 | 覆盖 |
| `backups/backup-*.pt` | 距上次备份满 30 分钟后的首个 PPO 更新边界。 | 最近 3 份 |
| `snapshots/snapshot-*.pt` | 训练交互每跨过 100 万步后保存。 | 最近 5 份 |
| `best.pt`、`best-*.pt` | 首次完整评估建立基线，此后评估胜率至少提高 5 个百分点时更新。 | 当前最佳和历次晋级版本长期保留 |
| `milestones/milestone-C*.pt` | 首次达成对应能力条件。 | 每级一份，长期保留 |

备份按墙钟计时，`backup_interval_seconds` 默认 `1800`，初次从启动时开始计时。快照用累计真实训练交互计步，`snapshot_interval_steps` 默认 `1000000`。同一轮跨过多个阈值时，保存这一轮最终权重，并以最后跨过的阈值命名。旧的 `[runtime] checkpoint_every` 可继续读取，`latest.pt` 统一按每轮保存。若在评估中途中断，从该轮检查点恢复会先补评估。

### 远端检查点回传

远端训练使用 100 万累计训练交互的快照间隔。本机连接已验证的 SSH 地址，监看本次训练的 `snapshots/` 目录。新快照完整下载后替换 `out/checkpoints/remote-fallback.pt`，本地始终保留一份可恢复训练的临时存档。

```powershell
python game-v0.114.0/tools/sync_remote_checkpoint.py root@HOST /path/to/run/snapshots --identity "$env:USERPROFILE/.ssh/verda" --watch
```

更换服务器时，用新任务的 SSH 地址和绝对快照目录启动监看。SSH 使用自定义端口时传 `--port`。省略 `--watch` 则同步一次，适合训练结束时补取最新的百万步快照。

### 独立评估

用 [evaluate_routed.py](../game-v0.114.0/python/evaluate_routed.py) 加载指定检查点并保存 JSON 报告。默认沿用检查点里的评估局数、种子、难度和设备，命令行可以覆盖。训练内评估也调用这个文件，新增和调整评估指标集中在此处。

独立评估时，`--map-search-budget N` 只覆盖本次每个地图决策最多评估的完整路径数。对比预算时固定检查点、`--seed`、`--episodes`、`--ascension` 与 `--envs`，为各档指定独立输出文件。报告的 `map_search_budget` 是上限，`map_value.paths_per_decision` 是实际均值。`elapsed_seconds` 记录整批对局采样耗时，排除模型加载和环境创建。

```powershell
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/evaluate_routed.py --checkpoint out/routed-smoke/latest.pt --output out/routed-smoke/standalone-evaluation.json --episodes 128
```

### 能力里程碑

普通评估按 `evaluation.seed` 生成对局。与 Map 离线训练共用的快照评估每次重新抽取种子。只有请求的所有局都到达真实终局才更新最佳或里程碑。`evaluation.ascension` 省略时沿用训练难度，`evaluation.every_iterations = 0` 关闭轮次评估。快照评估和离线更新由 `map_training.offline_after_snapshot` 控制。`best_min_win_rate_delta` 默认 `0.05`。

`evaluation.every_training_steps` 默认为 `0`。设为正数时，在累计训练交互首次跨过对应倍数的 PPO 轮次后评估。只按训练交互评估时，将 `evaluation.every_iterations` 设为 `0`。每次交互里程碑的报告保存在 `evaluations/evaluation-<阈值>.json`，记录触发阈值、实际训练步数、逐局结果、卡牌奖励以及各 Resource 选项的可选次数、选中次数和选中率。

`evaluation.evaluate_initial = true` 在首次采样前完成 0 步评估和对应快照。设置 `evaluation.reward_gate_threshold` 后，步数里程碑的完整评估可推进奖励门槛。第一幕通关率严格超过该值时启用第一幕门槛，之后第二幕至少三胜的全局比例达到该值时改用三胜门槛。每次完整评估最多推进一级。整数 M 快照保留评估前的奖励门槛，`latest.pt` 包含评估结果和下一轮使用的门槛。

`evaluation.act2_clear_gate_threshold` 可在第二幕三胜门槛阶段继续监测第二幕 Boss 通过率。完整检查点评估达到该比例后，下一轮使用 `reward.require_act2_clear`。通过率使用进入第三幕或通关的局数除以全部评估局数。

`reward.max_act2_boss_remaining_hp_ratio` 启用第二幕 Boss 血量门槛。击败该 Boss，或战败结算时的剩余血量不超过开场最大血量合计乘以该比例，可获得组内排名回报。两个有血量记录的 Boss 战败局如果停在同一楼层，剩余血量比例较低的一局排名更高。未达血量门槛的终局回报为 `-1`。同时配置 `evaluation.act2_clear_gate_threshold` 时，达到评估阈值的检查点会切换到抵达第三幕门槛。

| 里程碑 | 达成条件 |
| --- | --- |
| C0 | 首轮采样前的随机初始化权重。 |
| C1 | 至少 80% 的评估局通过第一幕，以进入第二幕为准。可用 `act1_clear_rate` 调整。 |
| C2 | 至少 80% 的评估局到达第三幕。可用 `act3_reach_rate` 调整。 |
| C3 | A10 胜率达到 10%。 |
| C4 | A10 胜率达到 30%。 |
| C5 | A10 胜率达到 50%。 |
| C6 | A10 胜率达到 70%。 |
| C7 | A10 胜率达到 90%。 |

各级独立判断，同一次评估达到多个门槛会同时归档。评估胜率和到达率按该次完整评估的样本计算，评估结果随晋级检查点保存。

### 日志

`models.map` 的 `collected` 是当轮监督计划数，`ancient` 为其中先古预规划数。`samples` 是实际训练样本数，另有 `updates`、`loss`、`head_loss`、`head_samples` 和梯度范数。`online_versions` 对应轮末在线权重，`versions` 对应最终发布版本。`map_offline` 单列离线来源版本、训练计数和耗时，`map_samples` 为累计训练样本数。评估的 `map_value` 记录搜索路径数、决策数及各头有效计划的平均预测概率、实际正例率和 Brier 分数。每条采用的计划计一次，同局决策共享终局。

JSONL 记录训练和评估交互量、模型参数量、学习率以及两套 PPO 的损失、KL、熵、裁剪比例、梯度范数和有效样本数。Explained Variance 比较采样时的旧 Value 与当前 GAE Return，Return 方差为零时记为空。评估记录难度、完成局数、胜率、通过第一幕与到达第三幕的比例，以及真实终局楼层分布。未凑齐真实终局时，各比例记为空。GPU Hours 是 CUDA 轮次的运行时长，GPU 利用率字段是设备级采样，缺少 CUDA 或遥测依赖时为空。环境进程与 Python 的 CPU 时间、IPC 等待、Python 发包和解码、组批、前向与抽样耗时分别记录。

每轮的 `card_rewards` 记录本轮训练采样中的卡牌奖励决策数、抓牌次数和整体抓牌率，`alternatives` 分别记录跳过、重抽等选项。`cards` 按词表牌名记录每张牌的 `offered`、`picked` 和 `pick_rate`。同一张牌在同一决策中重复出现时只计一次。汇总多轮时先分别加总选中次数与出现次数，再相除。

`training_floor_pass_rates` 逐层记录到达与通过局数、占本轮所有局的比例，以及到达该层后通过的比例。进入更高楼层或在本层通关都计为通过。

### 短时性能测试

```powershell
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/tools/bench_routed_rollout.py --envs 4 --wait-ms 0 0.25 1 --engine-timing
```

下表为 Map g1 的历史数据。测试使用固定游戏 Seed 与策略 Seed、8 个完整 Defect 局和 16 维测试网络。计时从首次采样请求开始，进程创建与词表查询在计时之外。相同 FP32 轨迹包含 640 次环境决策。首次请求时其他进程可能仍在初始化。各轮的缓存和 JIT 热身状态会影响短测波动。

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
