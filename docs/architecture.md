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
- `Engine/MapTopology.cs` 为公开地图 DAG 提供永久连线，包括强制 Boss 连线。`RunSession.MapDecision` 按游戏规则生成合法的下一节点动作和当前可用的药水动作。
- `Engine/Obs/PublicObservation.cs` 为六个角色编码格式 32 的传输帧。Python 在路由后提取各模型的专属输入。 [公开传输格式](observation-schema.md) · [双模型观测](policy-observations.md)
- `Vocab.cs` 以 `engine/catalog/vocab.txt` 的行号映射实体和公开意图。词表只追加，编码先查 `aliases.txt`，如 `CARD.TWIN_SHOT` 沿用 `CARD.RAPID_SHOT` 的 ID。候选行和对象引用只在当前帧有效，实体词表 ID 在帧间复用。
- `catalog/v0.114.0/catalog.json` 提供课程和离线工具用的静态数据。策略与价值网络共用公开状态。地图候选的来源引用指向真实节点实体。

## 训练与评测入口

`python/train_routed.py` 用 `VecEnv` 采集完整对局，用共享终局奖励分别更新 Combat 和 Resource。检查点评估和独立评估使用同一个 `python/evaluate_routed.py`。配置和检查点迁移见 [双模型训练实验](dual-routed-experiments.md)。

`python/train_defect.py` 与 `python/evaluate_defect.py` 提供单策略训练与评测。`curriculum.py` 生成整局与战斗练习配置，`actor.py` 将轨迹写入有界队列，`train.py` 聚批并执行 PPO。`features.py` 把 `Obs` 转成 `PolicyValueNet` 使用的 `Ragged` 批次。旧单策略检查点可用 `engine/catalog/` 下的历史内容目录按特征名对齐。

## 决策路由与状态编码

| 模型 | 决策 |
| --- | --- |
| Combat | 出牌、结束回合、战斗内药水，以及战斗效果触发的选牌或确认。 |
| Resource | 战斗外决策，包括地图节点、先古遗物、奖励、战斗外选牌、商店、篝火、宝箱、事件、小游戏和药水。 |

两者各自使用实体 Token Transformer、候选评分头和价值头。Combat g1 的现行架构沿用战斗实体、卡牌、意图、动作空间及隐藏层配置。Resource g3 的 Transformer 为 384 维、6 层、8 头、FFN 1536，地图 GNN 为 128 维，两个输出头的中间层均为 384 维。配置来自 `sts2rl/entity_models.toml` 和实验 TOML 中的模型覆盖。候选通过帧内引用读取来源与目标的上下文化表示，价值头读取状态 Token。 [字段、张量和引用](policy-observations.md)

Resource 的 `MAP_MOVE` 与该帧的其他合法动作共用候选评分、Categorical 抽样和 `env.step(action_index)`。每个地图移动候选引用一个真实节点，每次只执行抽到的下一节点。先古遗物选择直接使用资源状态与当时已公开的地图。单候选的行为概率为 1，动作仍进入轨迹。

## Resource 地图拓扑编码

`MapTopology.from_frame` 读取当前幕公开的真实地图 DAG。它复用已解析的静态节点、坐标和永久连线。每个 Resource 页面只要有图，就把原图节点与牌组、遗物、药水、玩家状态、金币及 Boss 一起编码。地图未生成时，输入序列仅包含当下实体。

`ReverseDAGGNN` 对批内不同图的同一层进行合并，从 Boss 端逆向传播。节点表示由类型、位置、出度及直接后继表示共同决定。128 维输出投影到 Resource 隐藏维度，按真实节点 ID 对齐并加到相应实体 Token。已访问、当前位置、当前可选和飞靴次数来自本帧，实际额外可走的边由引擎的合法候选体现。双 Boss 的强制连线也进入图。

同批相同静态拓扑共用一次 GNN 计算。Transformer 用有效 Token 掩码处理变长图，GNN 用零向量填充层间邻接。固定权重推理可缓存拓扑嵌入，权重发布、更新、加载以及设备或精度变化时重新计算。训练小批从拓扑重算可微特征，梯度从 Resource 的 PPO 损失流经投影和 GNN。

## 同 Seed 分组与终局奖励

`GroupRolloutCollector` 将同一组的各局用相同游戏 Seed 重置。各局有独立的策略随机数生成器，Combat 与 Resource 在整轮使用同一组已发布的冻结权重。一个 Group 收齐真实终局后才计算组内排名。卡住或引擎出错的轨迹无法生成该组的训练奖励。`TerminalReward` 保存组结果、两个策略版本、实际 Alpha 和最终奖励。奖励记在该局最后一个真实环境步。

排名分为 `(严格落后局数 − 严格领先局数) / (K − 1)`。通关互为并列且领先所有失败，失败先按最终楼层比较。启用第二幕 Boss 血量门槛时，同一楼层两局都记录了 Boss 战败血量，剩余血量占开战总血量的比例较低者领先。其余同楼层对局并列。原始排名分组内均值为 0。通关最终奖励固定为 `+1`，失败最终奖励为 `(1 − alpha) × rank_reward + alpha × win_reward`，其中失败的 `win_reward` 为 `−1`。未达配置的奖励门槛时，终局奖励固定为 `−1`。默认 `alpha=0`，`alpha=1` 为纯二元奖励。可选的 `TerminalRewardConfig.binary_win_rate_threshold` 由调用方配置，只有传入的实测终局胜率严格超过它时才将该组的 `alpha` 设为 `1`。

## GAE、PPO 与检查点

一局的 `RolloutStep` 记录每个真实决策的公开帧、候选掩码、动作下标、行为对数概率、行为价值和角色对应的策略版本。Resource 使用整局的一条 GAE 链，地图动作参与同一条链及 PPO 的策略、价值和熵损失。Combat 每场战斗一条 GAE 链，出口用下一次实际决策的 Critic 值自举。真实终局自举为零，角色间跳过的环境步仍按原折扣累计。

`PPOInputCache` 在 CPU 打包公开实体、原始候选和拓扑引用，按小批洗牌重建有效宽度和节点映射。每次前向重新计算网络输出，保持 BF16 训练和推理支持。两个模型独立标准化 Advantage，并沿用 PPO clipping、KL 提前停止和原有分组采样机制。训练中的百万步事件按配置保存快照并可触发例行评估。评估只读取冻结权重。

## Combat Self-Imitation Learning

Combat 完成当轮 on-policy PPO 后，使用同一个 Adam 在独立历史缓冲区上执行 SIL。Resource 使用 PPO + GAE。当前轮的 Combat 决策在整轮更新成功后入库，最早下一轮可供回放。缓冲区按决策计容量，以 FIFO 和最大样本年龄淘汰记录。回放小批在合格历史记录中均匀抽取，每批内无放回。

回放保留 Combat 观测、合法候选及掩码、动作、采样版本、原始终局奖励、楼层、胜负、组内名次和排名分、奖励 Alpha 以及采集轮次。年龄为训练轮次与采集轮次之差。SIL 使用采样时的终局 Monte Carlo Return。使用默认环境折扣 1 时它等于原始终局奖励。配置环境折扣后，按完整轨迹中余下的真实环境转移计算。终局奖励和排名分在回放期间沿用原值。

SIL 策略项为 `−stop_gradient(max(Return − V, 0)) × log π(Action | Observation)`。价值项为 `0.5 × max(Return − V, 0)²`。小批内没有正误差时跳过 Adam 更新。 [Self-Imitation Learning，ICML 2018](https://proceedings.mlr.press/v80/oh18b.html)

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
