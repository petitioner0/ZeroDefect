# ZeroDefect v0.114.0 基础设施

## 无头主机与版本依赖

`engine/Sts2Headless/Sts2Headless.csproj` 是工作树中唯一的 .NET 项目，目标为 `net9.0`。它在构建时引用游戏目录中的 `sts2.dll`、`GodotSharp.dll` 和 `0Harmony.dll`，`GameAssemblies.cs` 在运行时从同一目录解析游戏及其依赖。版本从 `engine/game_version.txt` 读取。构建目录可以用 MSBuild 属性 `Sts2GameDir` 指定，运行时可用 `STS2_GAME_DIR` 覆盖。Release 的运行时配置还记录词表及遗物名单的绝对路径。资源从游戏目录的 `res/` 读取，`VirtualFs.cs` 把 `user://` 映射到用户目录下的 `.local/share/sls2/user`。

`Program.cs` 的 `serve` 模式先隔离标准输出，再由 `Bootstrap.cs` 初始化游戏模型和无头适配。Godot 替身、Harmony 补丁、`Pump.cs` 和界面替身让游戏程序集在无窗口的进程内推进。一份 `RunSession` 持有整局或战斗会话。游戏内部使用单例，因此并行度由独立进程提供。运行准备和命令见 [AGENTS.md](../AGENTS.md)。

## Python 与 C# 的接口

`Server.cs` 从 stdin 逐行读取 UTF-8 JSON，stdout 每条响应以小端 32 位整数给出负载字节数。响应可以是观测帧、词表文本或查询 JSON，取决于请求。错误响应在负载开头写入 32 位整数 `-1`，接 UTF-8 错误信息。日志走 stderr。Python 的 `sts2env/env.py` 启动子进程并读满帧，`protocol.py` 将观测负载解析为 NumPy 数组。

| 入口 | 约定 |
| --- | --- |
| `Sts2Env.reset_run(character, ascension, seed)` | 创建整局，从开场事件开始并返回 `Obs`。 |
| `Sts2Env.reset_combat(spec)` | 按 `Engine/CombatSpec.cs` 的字段开战斗练习。战斗模式具有独立终止条件。 |
| `Sts2Env.step(action)` | 传入最新帧 `0 <= action < obs.num_actions` 的一行，执行后返回下一帧。越界由服务端返回 `EngineError`。 |
| `Sts2Env.step_map_node(node_id)` | 在当前地图决策进入指定的下一真实节点。并行环境使用 `VecEnv.send_step_map_node(i, node_id)`。 |
| `Sts2Env.entity_vocabulary()`、`vocab()`、`player()` | 查询实体词表及别名、词表名称列表或玩家快照。双方使用相同词表顺序。 |
| `snapshot(slot)`、`restore(slot)`、`drop(slot)` | 进程内保存、恢复和释放局面。槽位随会话使用，克隆逻辑在 `Engine/Clone/`。 |
| `VecEnv.reset/step` | 先向各进程发送请求，再按进程序收取。 `step` 的 `None` 项本轮跳过。 |
| `VecEnv.send/send_step/recv_ready` | 以 `(进程下标, Obs 或 EngineError)` 返回已就绪结果，每个进程同时处理一条请求。Windows 用读线程等待子进程管道，POSIX 用 selector。 |

Python reset 和 step 返回项目自有的 `Obs`。终止与卡住状态用 `obs.done` 和 `obs.stuck` 表达。即时奖励、轨迹终止策略和训练目标由采样层处理。诊断时可打开 `labels=True`，按候选顺序查看动作描述。

## 观测、实体 ID 与合法动作

- `RunSession.GetDecision` 根据当前流程构造 `Decision.Choices`。战斗候选以游戏的 `CanPlay`、`CanPlayTargeting` 等可用性检查为基础，也枚举药水及结束回合。地图、事件、奖励、商店和选牌各有对应流程。每个候选携带执行回调，`RunSession.Choose` 执行后由引擎推进到下一个决策点。
- `Engine/MapPaths.cs` 为公开地图 DAG 提供永久连线，包括强制 Boss 连线。默认格式的地图动作对应合法下一真实节点，格式 31 可显式请求完整路径以做历史对照。
- `Engine/Obs/PublicObservation.cs` 为六个角色编码格式 32 的传输帧。Python 在路由后提取各模型的专属输入。 [公开传输格式](observation-schema.md) · [三策略观测](policy-observations.md)
- `Vocab.cs` 以 `engine/catalog/vocab.txt` 的行号映射实体和公开意图。词表只追加，编码先查 `aliases.txt`，如 `CARD.TWIN_SHOT` 沿用 `CARD.RAPID_SHOT` 的 ID。候选行和对象引用只在当前帧有效，实体词表 ID 在帧间复用。
- `catalog/v0.114.0/catalog.json` 提供课程和离线工具用的静态数据。策略与价值网络共用公开状态。路线的候选特征来自有效节点的类型 ID 与相对位置。

## 训练与评测入口

`python/train_routed.py` 用 `VecEnv` 收集整局轨迹，分别更新 Combat、Resource 和 Map 策略。训练内检查点评估和单独运行的整局评估共用 `python/evaluate_routed.py` 的指标定义。实验配置、检查点和恢复命令见 [三模型训练实验](routed-experiments.md)。

`python/train_defect.py` 与 `python/evaluate_defect.py` 提供单策略训练与评测。`curriculum.py` 生成整局与战斗练习配置，`actor.py` 将轨迹写入有界队列，`train.py` 聚批并执行 PPO。`features.py` 把 `Obs` 转成 `PolicyValueNet` 使用的 `Ragged` 批次。旧单策略检查点可用 `engine/catalog/` 下的历史内容目录按特征名对齐。

## Combat Model 和 Resource Model

`sts2rl.policy_observation` 从公开传输帧提取 Combat 和 Resource 的专属观测。两个模型使用各自的 Tokenizer、Encoder 和参数。候选用帧内引用读取来源、目标实体在注意力之后的表示。价值头读取状态 Token。 [字段、张量和引用](policy-observations.md)

默认超参数来自 `sts2rl/entity_models.toml` 的 `[defaults]`。`[combat]` 与 `[resource]` 可分别覆盖。模型的 `from_config(path)` 可读取其他同结构的 TOML 文件。`vocab_size` 对应引擎词表大小。

```python
from sts2rl.entity_models import CombatModel, collate_combat_observations
from sts2rl.policy_observation import CombatObservation

combat = CombatModel()
observation = CombatObservation.from_frame(combat_obs, strategic_path=planned_node_type_ids)
output = combat(collate_combat_observations([observation]))
action_index = output.sampled_action[0].item()
```

`action_distribution` 是按候选原行顺序排列的概率张量。批内填充位置的分数为负无穷，概率为 0。有合法动作时可以将抽样的行号直接传给 `env.step`。零候选行用 `-1` 表示无动作，对数概率及熵为 0，仍会返回状态价值。

Resource 使用 `ResourceObservation.from_frame` 和 `collate_resource_observations`。两个观测入口都接受完整已选路径的节点类型序列。已进入的首跳为距离 0，后续节点依序参与实体 Attention。空路径产生零个 Token。采样与回放保留同一份节点类型序列。

## Reverse DAG GNN

`sts2rl.map_gnn` 提供独立的 Act 拓扑编码器，供后续地图模型读取首跳的可达结构。`MapTopology.from_map` 提取公开节点类型、坐标和永久连线。真实节点 ID 用于连线索引与查表。飞靴连线由地图候选枚举按当前剩余次数处理。

有缓存拓扑时，`MapState.from_frame` 只从公开帧提取玩家状态、节点特征、任务、当前位置与合法首跳，复用原图的永久连线。节点与状态 Token 的对应关系在每次决策时重建，以适应牌组、遗物与任务的变化。

`ReverseDAGGNN` 默认使用 64 维。它把同批不同地图按层合并，从最终 Boss 向前传递消息。节点自身特征由类型、层、列和出度构成。共享线性层与 SiLU 融合自身特征和永久后继向量之和。飞靴余量、已访问、当前位置等变化量在静态编码以外处理。

```python
from sts2rl.map_gnn import MapTopology, ReverseDAGGNN, RolloutTopologyCache

topology = MapTopology.from_map(obs.map)
gnn = ReverseDAGGNN.from_vocabulary(env.entity_vocabulary())
cache = RolloutTopologyCache(gnn)
encoded = cache.get(topology, parameter_version=rollout_weight_version)
```

`encoded[node_id]` 查单个节点，`for_next_nodes` 按输入的首跳 ID 顺序为每条候选返回一个向量。首跳相同的候选共享向量。`RolloutTopologyCache` 在同一权重版本内复用整幕结果。后续读取会在权重发布版本变化、原地优化器更新或权重载入后重算。训练每次从原始 `MapTopology` 调用 `gnn(topology)`，由当前参数重算并参与反向传播。

## Map g2 完整路径规划

`sts2rl.map_policy.MapPolicyModel` 为每个真实决策生成一条当前幕的完整路径。`MapState` 保存公开实体、真实节点与 Token 的映射、地图拓扑、合法首跳、当前节点、飞靴次数及最终 Boss。每个地图节点在进入 State Transformer 前融合对应的 GNN 特征。一次规划只编码一次状态，所有候选复用全局向量及上下文化节点向量。

`sts2rl.map_planning.PathSearch` 在主机端用 UCT 搜索真实节点前缀。先按到终点的最少飞靴消耗过滤不可达后继，再扩展未探索的边并随机补全至最终 Boss。双 Boss 必须走完两站。不同前缀即使汇入同一节点，仍各有访问统计。已提交的叶子立即从可选集合移除，待评估路径暂占访问次数，返回后用预测概率更新整条前缀。整个搜索只读取公开地图。

每轮把所有环境的待评估路径合并。Path Transformer 输入全局向量、按真实节点 ID 提取的完整路径向量、位置及填充掩码。默认 `objective="remaining_mean"`，对各头的 sigmoid 概率等权平均。第一幕取第一幕通过率、第二幕通过率与整局胜率的平均值，第二幕取第二幕通过率与整局胜率的平均值，第三幕只用整局胜率。UCT 回传和最终完整路径排序共用这一分数。`objective="victory"` 可在各幕统一使用胜率。

```python
from sts2rl.map_policy import MapPolicyModel

model = MapPolicyModel(env.entity_vocabulary()).eval()
plan, = model.plan([map_obs], parameter_version=weight_version)
next_obs = env.step_map_node(plan.path.next_node_id)
```

`plan.path.node_ids` 保存整条路线，`node_type_ids` 保留 Combat 和 Resource 所需的类型序列。`tools/bench_map_policy.py --search-budget 64 --winged-boots` 可测实际地图搜索时间及评估路径数。

## 三策略采样与 PPO 输入

`sts2rl.routed_rollout.RoutedRolloutCollector` 在 `VecEnv` 上并行采样，按当下决策的归属分组推理。

| 模型 | 决策 |
| --- | --- |
| Combat | 出牌、目标、结束回合、战斗内药水，以及战斗效果触发的选牌和确认。 |
| Resource | 战斗奖励、卡牌奖励、卡包、战斗外选牌、商店、篝火、宝箱、事件和事件小游戏。房间里的战斗外药水使用和丢弃随这些决策处理。 |
| Map | 当前幕的完整 Current-to-Boss 路径。采样器通过 `map_moves_only` 让地图帧只提供移动候选，进入房间后再处理药水。 |

Resource 启用路径条件时，先古遗物选择前先规划并将类型序列直接交给 Resource，不发送移动。正式地图决策时重新规划，只执行一次 `step_map_node`。如果引擎返回的位置与首跳相符，Combat 和 Resource 从距离 0 开始读取完整类型序列。实际位置不符、换幕或独立战斗时清空旧路径。

`EpisodeTrajectory.steps` 只含真实环境转移。`RolloutStep` 保存 Combat 和 Resource 的动作、策略版本、行为概率、价值及奖励等。`MapMove` 保存实际移动和采用的计划，只参与真实交互与区间折扣计数。`map_plans` 按时间记录实际采用的移动计划与先古预规划。`collate_ppo` 只接受 Combat 和 Resource，要求三个采样版本一致。

## 同 Seed 分组与终局奖励

`GroupRolloutCollector(env, k=16)` 让各局以相同的游戏 Seed 从开局独立推进。环境槽位完成后立即补入下一局，可同时推进多个 Group。整批持有同一份 `RolloutPolicies`，每个 Group 等齐自己的 K 个真实终局后计算排名。每局以独立的 CPU 策略生成器跨模型抽样。游戏 Seed、Group ID 和各局的策略种子只用于引擎重置、抽样与记录。

```python
from sts2rl.group_rollout import GroupRolloutCollector

with VecEnv(4) as env:
    group = GroupRolloutCollector(env).collect(
        policies, character="DEFECT", ascension=0, game_seed="ZDGRP",
    )
ppo = collate_ppo([group.batch], combat_model)
```

整个 Group 到达真实终局后，`episode.terminal_reward` 保存最终楼层和胜负、按采样顺序排列的组内结果、`rank_reward`、`win_reward`、实际 `alpha`、`final_reward` 和三个策略版本。有轨迹卡住或引擎报错时，整组不生成训练奖励。终局奖励写入该局最后一个环境步。

排名分为 `(严格落后局数 − 严格领先局数) / (K − 1)`。通关互为并列且领先所有失败，失败按最终楼层比较，同楼层并列。原始排名分组内均值为 0。通关最终奖励固定为 `+1`，失败最终奖励为 `(1 − alpha) × rank_reward + alpha × win_reward`，其中失败的 `win_reward` 为 `−1`。默认 `alpha=0`，`alpha=1` 为纯二元奖励。可选的 `TerminalRewardConfig.binary_win_rate_threshold` 由调用方配置，只有传入的实测终局胜率严格超过它时才将该组的 `alpha` 设为 `1`。

## Combat、Resource PPO 与 Map 监督学习

Resource 从格式 32 的候选列批量构造动作索引、掩码和商店特征，选包及小游戏保留扩展字段解码。状态输入合并为整数与浮点缓冲区后传到模型设备。

当 PPO 配置多次遍历时，`sts2rl.ppo_inputs.PPOInputCache` 在 CPU 分块打包当前模型本轮的公开输入，去除填充。每个小批按本次随机排列恢复实体、所属关系、数值列与候选位置，沿用原战略路径和动作校验。网络前向及梯度每次重新计算。缓存只在对应模型的更新函数内存活，不写入检查点。若第一遍就因 KL 提前停止，已预处理的部分样本可能不会参与更新。

`RoutedPPOTrainer.run_iteration` 用同一份冻结快照采完本轮所有组，再按角色更新。Combat 每场战斗一条 GAE 链，Resource 每局一条。Combat 出口按下一次有 Critic 的实际决策自举。若中间有地图移动，将其奖励与折扣计入区间。真实终局自举为零。Resource 各次决策之间同样按真实转移折叠。两个模型分别标准化 Advantage 并执行 PPO。Map 没有 PPO 或 GAE 链。

`sts2rl.map_training.adopted_samples` 只从真实终局收集采用的计划，保留决策时的公开状态与拓扑、完整路径 ID、首跳（先古为 `None`）、版本、幕、楼层和终局。每个样本估计采用当前规划、执行首跳并允许后续重规划时的结果。未执行候选的网络预测只用于搜索。标签与组内排名和奖励门槛独立。

| 输出头 | 正例 | 参与损失的决策 |
|---|---|---|
| `act1_clear` | 终局已进入第二幕或获胜 | 第一幕 |
| `act2_clear` | 终局已进入第三幕或获胜 | 第一、二幕 |
| `victory` | 整局获胜 | 所有幕 |

在线训练每轮默认 64 局。只打乱当前轮计划并遍历一次，最后不足一个小批的计划也参与更新。训练器和检查点不保留 Map 轨迹。

每次跨过百万步，先保存三模型在线快照。冻结三模型，每次离线训练从系统随机源抽取新的批次种子，默认生成 1,500 个不同的游戏种子和对应的策略种子。一次采样同时生成快照评估报告和 Map 监督数据。评估器逐局汇总指标，临时文件仅存被采用的 Map 计划和终局。采完所有局后按种子顺序整理计划，打乱后训练 Map，关闭临时文件。Combat、Resource、SIL 和在线交互时钟保持不变。完成后用新 Map 更新 `latest.pt`，恢复联合训练。报告保存批次种子 `sampling_seed` 和逐局种子。单独评估仍沿用 `evaluation.seed` 或命令行指定的种子。

每个头的 BCE 按该头有效样本数归一化，再对有效头取平均。小批内没有适用样本的头跳过 Adam 更新。模型独立持有 Adam、采样 RNG 和版本。三者在整轮成功后一起发布。Map 未更新时保留已有推理缓存。

```powershell
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/train_routed.py --iterations 10 --output out/routed/latest.pt
```

命令行通过 `--config` 读取统一的实验 TOML。默认 `gamma_env=1.0`、`lambda_env=0.99`、`clip=0.2`、`epochs=2`、`value_loss_coefficient=0.5`、`entropy_coefficient=0.01`、`target_kl=0.02`。Combat 和 Resource 的默认学习率为 `3e-4`、小批为 128，Map 的默认学习率为 `1e-4`、监督小批为 64。若配置 `reward.binary_win_rate_threshold`，命令行按上一轮的真实终局胜率应用 Rank-to-Win 的切换规则。 [配置与恢复说明](routed-experiments.md)

## Combat Self-Imitation Learning

Combat 完成当轮 on-policy PPO 后，使用同一个 Adam 在独立历史缓冲区上执行 SIL。Resource 继续使用 PPO + GAE，Map 独立进行路径监督学习。当前轮的 Combat 决策在整轮更新成功后入库，最早下一轮可供回放。缓冲区按决策计容量，以 FIFO 和最大样本年龄淘汰记录。回放小批在合格历史记录中均匀抽取，每批内无放回。

回放保留 Combat 观测、路径条件、合法候选及掩码、动作、采样版本、原始终局奖励、楼层、胜负、组内名次和排名分、奖励 Alpha 以及采集轮次。年龄为训练轮次与采集轮次之差。SIL 使用采样时的终局 Monte Carlo Return。使用默认环境折扣 1 时它等于原始终局奖励。配置环境折扣后，按完整轨迹中余下的真实环境转移计算。终局奖励和排名分在回放期间沿用原值。

SIL 策略项为 `−stop_gradient(max(Return − V, 0)) × log π(Action | Observation, Path)`。价值项为 `0.5 × max(Return − V, 0)²`。小批内没有正误差时跳过 Adam 更新。 [Self-Imitation Learning，ICML 2018](https://proceedings.mlr.press/v80/oh18b.html)

实验 TOML 的 `[sil]` 段配置回放。下列为默认值，`value_loss_coefficient=0` 关闭价值项，`loss_coefficient=0` 关闭 SIL。

```toml
[sil]
loss_coefficient = 0.1
value_loss_coefficient = 0.1
replay_batch_size = 64
buffer_capacity = 4096
replay_update_ratio = 0.25
max_sample_age = 8
reset_interval_steps = 1_000_000
```

回放小批数按当轮实际 Combat PPO 更新次数乘以 `replay_update_ratio` 决定，累积小数额度。历史样本不足时可用较小的小批，空缓冲区时本轮整数额度跳过。日志 `combat_sil` 记录合格历史样本和抽中样本的年龄直方图、正误差比例、淘汰量，以及历史、上一轮与当前轮的终局楼层直方图。楼层按局计数。训练进程持有有界回放缓冲区，并在完整实验检查点里保存压缩回放和原始终局元数据。

Combat SIL 默认在累计真实训练交互跨过每个百万步时，于该轮更新结束后清空回放缓冲区和剩余回放额度。该轮检查点保存空缓冲区，日志 `combat_sil.reset_at_training_steps` 记下跨过的阈值。`reset_interval_steps = 0` 可关闭定期清空。
