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

`sts2rl.map_gnn` 提供独立的 Act 拓扑编码器，供后续地图模型读取首跳的可达结构。`MapTopology.from_map` 只提取公开节点类型和永久连线。层级用于安排计算顺序，真实节点 ID 用于连线索引和查表。飞靴连线由地图候选枚举按当前剩余次数处理。

`ReverseDAGGNN` 默认使用 64 维。它从 Boss 所在层向前逐层计算，按层批量更新节点。每个节点用共享的线性层和 SiLU 融合自己的类型嵌入与直接后继嵌入之和。节点表示仅来自静态图。普通求和聚合存在结构歧义，例如两条分支共享同一个后继，或者各自连接到结构和类型相同的后继时，根节点可能得到相同表示。

```python
from sts2rl.map_gnn import MapTopology, ReverseDAGGNN, RolloutTopologyCache

topology = MapTopology.from_map(obs.map)
gnn = ReverseDAGGNN.from_vocabulary(env.entity_vocabulary(), hidden_size=64)
cache = RolloutTopologyCache(gnn)
encoded = cache.get(topology, parameter_version=rollout_weight_version)
next_ids = [node.node_id for node in obs.map.nodes if node.selectable]
candidate_topology = encoded.for_next_nodes(next_ids)
training_embeddings = gnn(topology)
```

`encoded[node_id]` 查单个节点，`for_next_nodes` 按输入的首跳 ID 顺序为每条候选返回一个向量。首跳相同的候选共享向量。`RolloutTopologyCache` 在同一权重版本内复用整幕结果。后续读取会在权重发布版本变化、原地优化器更新或权重载入后重算。训练每次从原始 `MapTopology` 调用 `gnn(topology)`，由当前参数重算并参与反向传播。

## Map Policy Model

`sts2rl.map_policy.MapPolicyModel` 以自回归方式生成一条从当前位置到最终 Boss 的战略路径。首步区分合法真实节点，随后按节点类型选择。每个抽象前缀维护全部兼容的真实节点和可用飞靴次数。规划器使用反向可达性排除无法到达最终 Boss 的后继。双 Boss 地图只有走到第二个 Boss 才完成。

每次决策穷举未来 `lookahead_depth` 层内合法的局部类型序列，默认 4 层。相同下一选择下，类型序列相同的局部路径合并，所有兼容节点仍参与后续展开。局部序列用类型和相对位置嵌入，经 Path Transformer 编码后在候选内取均值。每个首跳或节点类型只占 softmax 的一项。Map 专属状态 Tokenizer 读取持久资源和公开地图节点，沿整条规划复用一次状态编码。状态、路径和 GNN 分支读取同一份 Map 内容 Embedding，各自生成上下文。每一步另编码已经生成的前缀，并对每个节点类型候选的全部兼容真实节点取 GNN 向量均值。Critic 使用实际状态、前缀和当前候选上下文，在选择前估计价值。完成规划后，Critic 还会基于完整路线估计确定性首跳执行前的价值。

```python
from sts2rl.map_policy import MapPolicyModel

model = MapPolicyModel(env.entity_vocabulary()).eval()
with torch.inference_mode():
    plan, = model.plan([map_obs], parameter_version=weight_version)
next_obs = env.step_map_node(plan.path.next_node_id)
```

`plan.path` 包含首个真实节点 ID 和完整类型序列。`plan.selections` 保存各个前缀的动作、行为对数概率和价值。`tools/bench_map_policy.py --lookahead-depth 4 --winged-boots` 测量实际地图上的完整规划时间和每步局部路径峰值。梯度前向从原始 DAG 重算 GNN。

## 三策略采样与 PPO 输入

`sts2rl.routed_rollout.RoutedRolloutCollector` 在 `VecEnv` 上并行采样，按当下决策的归属分组推理。

| 模型 | 决策 |
| --- | --- |
| Combat | 出牌、目标、结束回合、战斗内药水，以及战斗效果触发的选牌和确认。 |
| Resource | 战斗奖励、卡牌奖励、卡包、战斗外选牌、商店、篝火、宝箱、事件和事件小游戏。房间里的战斗外药水使用和丢弃随这些决策处理。 |
| Map | 当前幕的完整 Current-to-Boss 路径。采样器通过 `map_moves_only` 让地图帧只提供移动候选，进入房间后再处理药水。 |

在先古遗物选项出现时，Map 先从当前幕生成一条到最终 Boss 的路线，并将完整节点类型序列交给 Resource 选遗物。该次规划不发送移动指令，规划中的选择与其他 Map 虚拟步一起计算 GAE 和 PPO。到达正式地图决策后，Map 用更新后的观测重新规划，采样器提交一次 `step_map_node`。引擎确认实际进入首跳后，Combat 和 Resource 读取路线，当前房间相对位置为 0。独立战斗或实际位置与计划不符时，路径输入为空。

同一条轨迹按决策顺序记录虚拟选择、首跳执行和房间动作。规划中的选择复用同一份真实观测及 `Obs.steps`。每步保留角色、策略版本、采样前价值、动作行、行为对数概率、合法掩码、奖励、折扣、GAE lambda 和终止标记。真实环境步还根据观测中的战斗进行状态、累计战斗胜场和真实终止状态记录战斗结束。地图虚拟步保存规划前缀和兼容节点集合，PPO 从这些数据重建局部路径。到达采样步数上限时，采样器记录下一真实决策的 Critic 价值。

```python
from sts2env import VecEnv
from sts2rl.entity_models import CombatModel, ResourceModel
from sts2rl.map_policy import MapPolicyModel
from sts2rl.routed_rollout import PolicyVersions, RolloutPolicies, RoutedRolloutCollector, collate_ppo

with VecEnv(1) as env:
    combat, resource = CombatModel(), ResourceModel()
    map_model = MapPolicyModel(env.envs[0].entity_vocabulary())
    policies = RolloutPolicies(combat, resource, map_model, PolicyVersions(0, 0, 0))
    batch = RoutedRolloutCollector(env).collect([
        {"mode": "run", "character": "DEFECT", "ascension": 0, "seed": "ZDROLLOUT"},
    ], policies)

ppo = collate_ppo([batch], map_model)
logp, value, entropy = ppo.evaluate(map_model.eval())
```

在优化器更新之间创建 `RolloutPolicies`，对应版本的评估副本贯穿整批采样。发布新权重时使用新版本号。`collate_ppo` 只接收三个策略版本均相同的采样批次，评估时按记录的动作行计算对数概率。地图评估从原始 DAG 重算表示，保留梯度。采集器默认将金币和名单内的遗物也交给 Resource，可用 reset 的 `auto_gold` 和 `auto_relics` 恢复自动领取。

## 同 Seed 分组与终局奖励

`GroupRolloutCollector(env, k=16)` 让各局以相同的游戏 Seed 从开局独立推进。环境槽位完成后立即补入下一局，可同时推进多个 Group。整批持有同一份 `RolloutPolicies`，每个 Group 等齐自己的 K 个真实终局后计算排名。每局以独立的 CPU 策略生成器跨模型抽样。游戏 Seed、Group ID 和各局的策略种子只用于引擎重置、抽样与记录。

```python
from sts2rl.group_rollout import GroupRolloutCollector

with VecEnv(4) as env:
    group = GroupRolloutCollector(env).collect(
        policies, character="DEFECT", ascension=0, game_seed="ZDGRP",
    )
ppo = collate_ppo([group.batch], map_model)
```

整个 Group 到达真实终局后，`episode.terminal_reward` 保存最终楼层和胜负、按采样顺序排列的组内结果、`rank_reward`、`win_reward`、实际 `alpha`、`final_reward` 和三个策略版本。有轨迹卡住或引擎报错时，整组不生成训练奖励。终局奖励写入该局最后一个环境步。

排名分为 `(严格落后局数 − 严格领先局数) / (K − 1)`。通关互为并列且领先所有失败，失败按最终楼层比较，同楼层并列。原始排名分组内均值为 0。通关最终奖励固定为 `+1`，失败最终奖励为 `(1 − alpha) × rank_reward + alpha × win_reward`，其中失败的 `win_reward` 为 `−1`。默认 `alpha=0`，`alpha=1` 为纯二元奖励。可选的 `TerminalRewardConfig.binary_win_rate_threshold` 由调用方配置，只有传入的实测终局胜率严格超过它时才将该组的 `alpha` 设为 `1`。

## 三模型 PPO 与 GAE

`RoutedPPOTrainer.run_iteration` 用同一份冻结快照采完本轮所有组，在优化前按专家拆分轨迹并计算 GAE。三个 Critic 都预测当前联合策略下的期望终局奖励。

- Combat 每场战斗形成一条链。正常结束时，用战斗结束后第一个真实决策状态的冻结 Critic 价值自举，同时结束该场 Advantage 递归。战斗直接导致真实终局时，使用终局奖励，自举价值为 0。
- Resource 和 Map 各自在一局内形成一条链。下一价值来自本专家的下一次决策，最后一次决策累计到真实终局，自举价值为 0。Map 保留每个虚拟规划步和确定性首跳执行步。虚拟步折扣为 `gamma_plan=1`，递归用 `lambda_plan`。最后一个虚拟步以首跳执行前的价值为下一价值。

一段从当前决策开始，到下一链内决策、战斗出口或真实终局之前结束。每个真实环境步（含首跳执行）沿用所属模型的 `gamma_env`，虚拟规划步奖励为 0。该段有效折扣为各步折扣的乘积，每笔奖励乘上段内此前各步的折扣，默认折扣为 1 时直接求和。GAE 每接续一个链内决策，只乘一次当前步的 `lambda_env` 或 `lambda_plan`。组合后的奖励与折扣沿用完整轨迹的折扣回报语义。

按步数截断的采样可用于诊断。尚未结束的链若缺少同专家的下一状态，就以该专家最后一个已记录决策的价值作为该链的自举。已结束的战斗仍使用实际出口状态的价值。

PPO 使用每个虚拟选择自己的 PPO ratio、Advantage 和 Value Target。单候选步保留价值学习。按步类型配置的策略和价值损失权重分别按该类型的样本数归一化。训练日志按角色和步类型输出策略损失、价值损失、熵、近似 KL 和原始 Advantage 分布。三套权重在一轮更新成功后一起发布，发生优化错误时恢复权重和 Adam 状态。

```powershell
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/train_routed.py --iterations 10 --output out/routed/latest.pt
```

命令行通过 `--config` 读取统一的实验 TOML。默认 `gamma_env=1.0`、`lambda_env=0.99`、`clip=0.2`、`epochs=2`、`value_loss_coefficient=0.5`、`entropy_coefficient=0.01`、`target_kl=0.02`。Combat 和 Resource 的默认学习率为 `3e-4`、小批为 128，Map 的默认学习率为 `1e-4`、小批为 8。若配置 `reward.binary_win_rate_threshold`，命令行按上一轮的真实终局胜率应用 Rank-to-Win 的切换规则。 [配置与恢复说明](routed-experiments.md)

## Combat Self-Imitation Learning

Combat 完成当轮 on-policy PPO 后，使用同一个 Adam 在独立历史缓冲区上执行 SIL。Resource 和 Map 继续使用各自的 PPO + GAE。当前轮的 Combat 决策在整轮更新成功后入库，最早下一轮可供回放。缓冲区按决策计容量，以 FIFO 和最大样本年龄淘汰记录。回放小批在合格历史记录中均匀抽取，每批内无放回。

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
