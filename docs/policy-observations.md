# Combat、Resource 与 Map 的观测和 Tokenization

v0.114.0 三策略按当前决策路由。Combat 处理出牌、回合结束和战斗中选牌，Resource 处理战斗外选牌和资源页面，Map 逐步生成完整路径。每个入口接收自己的 Observation，由各自的 Tokenizer 和 Encoder 生成策略与价值所需的上下文。三套模型各自持有可训练参数，共用词表 ID 和 Transformer Block 实现。

## 传输帧与模型输入

| 实际入口 | 审计结果 | 设计落点 |
| --- | --- | --- |
| C# `EncodePublic` → `sts2env.protocol` → `Obs` | 格式 32 同帧写入永久资源、地图和当前决策，战斗中另含战斗实体。退出战斗后仍写玩家生物行。Python 的三个命名视图各自覆盖一部分字段，详情如卡牌附属状态、选牌提示、商店、事件和任务仍需读取原始公开行。 | 把格式 32 作为本次审计的数据来源。路由后按下表构造三个类型化观测，策略入口直接接收角色观测。线协议的列宽、历史兼容列和保留位属于解码层。 |
| `sts2rl.policy_observation` → 角色 Tokenizer 和 Encoder | `Obs` 保留原始行号，三种角色 Observation 提取各自字段。 | 每类动态数值投影使用该模型实际声明的宽度。候选引用重映射到角色序列。 |
| `_ActivePath.after_move` → Combat 或 Resource | 完整选中路径以节点 Token 参加实体 Attention，当前真实首跳标为相对距离 0。 | 各模型对有效路径节点编码。 |
| `MapPolicyModel.plan`、`collate_map_steps` | 采样和 PPO 都使用已选前缀、局部路径 Transformer 与 Reverse DAG GNN。 | 分别编码真实状态、路径节点和拓扑。 |

审计入口见 [公开观测编码](../game-v0.114.0/engine/Sts2Headless/Engine/Obs/PublicObservation.cs)、[Python 公开视图](../game-v0.114.0/python/sts2env/observation.py)、[决策路由](../game-v0.114.0/python/sts2rl/decision_router.py)、[Combat 与 Resource 组批](../game-v0.114.0/python/sts2rl/entity_models.py)、[路径交接](../game-v0.114.0/python/sts2rl/routed_rollout.py) 和 [Map 策略](../game-v0.114.0/python/sts2rl/map_policy.py)。

## Token 和索引约定

每个模型用自己的参数计算 `E_id(content_id) + E_type(token_type) + E_ctx(context) + W_type · x + E_pos(distance)`。其中 `x` 只包含该 Token 类型声明的有序字段，缺少数值的类型省略投影。Context 表示牌区、归属、页面或实体在当前决策中的角色。相对位置项用于路径节点。不同区域的同名卡、持有与待买的同名药水，以及 Map 的路径与 DAG 中相同类型的节点，均查本模型同一行基础 Embedding。附魔、任务、意图等带独立内容 ID 的对象可形成自己的 Token。

每类数值单独打包为 `float32[N_type, k_type]`，配 `int64[N_type]` 的展平 Token 位置，经一次线性投影写回序列。布尔值用 0/1。HP、金币、伤害、层数等幅度用 `sign(x) * log1p(abs(x))`，显式坐标、槽位和位置索引保留原值。字段表中的 `k` 对应方括号内的数值字段数。

- 词表 0 用作填充或无内容，1 表示未知内容。没有内容 ID 的有效 Token 依靠 Type 和 Context 区分，由有效掩码判定其是否存在。
- `instance_id`、`owner_ref`、`action_index` 和地图 `node_id` 用于寻址。选中状态、牌区、真实球槽和公开牌堆顶位置属于输入信号。未知的抽牌顺序、隐藏 RNG、未来遭遇或奖励、卡牌静态评分和行动结果预演均排除。
- 实体带附属关系时，Tokenizer 将原帧引用重映射为当前序列内的 `owner_ref`。Encoder 在每层 Attention 的 owner 与 child 两个方向加一个本模型学习的标量偏置，其他有效 Token 照常双向注意。这样同种敌人的两条意图和同名卡的附魔仍能关联各自实例。

## Combat Observation

格式 32 的训练入口以整批 `tok_ints`、`tok_feats` 和 `cand_ints` 构建 `CombatBatch`。数组投影保留本帧候选顺序、所属关系和战略路径距离。同一批次的整数列和数值列各合并传输一次。`CombatObservation.from_frame` 提供逐帧公开视图和对照实现。 [数组组批](../game-v0.114.0/python/sts2rl/combat_arrays.py)

| 字段和基数 | 内容 ID、Context 与动态字段 | 来源 |
| --- | --- | --- |
| `combat_state` × 1 | 角色 ID，Context 为战斗主界面或战斗选牌。`g0` 使用 `[turn, energy, max_energy]`，`k=3`。`g1` 启用 `extended_observation` 后追加 `[hp_ratio, missing_hp, deck_size, upgraded_card_count]`，`k=7`。`hp_ratio` 保留原值，其余新增字段用 `log1p`。本 Token 作状态读出。 | `Global`、HP 头字段、永久牌组 |
| `run_context` × 1 | 数值 `[gold, ascension, potion_capacity]`，`k=3`。玩家 HP 和 MaxHP 直接读对应场上生物 Token。公开幕和 Boss 各用内容 ID Token，Boss 用首战或次战 Context。 | `Global`、Boss 头字段 |
| `creatures[]` | 角色或敌人 ID，Context 为玩家、友方或敌方。数值 `[hp, max_hp, hp_known, block, alive, hittable, reviving]`，`k=7`。隐藏血量时 HP、MaxHP 置 0，以 `hp_known` 区分。已公开的阶段可挂所属生物，数值 `[phase]`，`k=1`。 | `EncodeCreature` |
| `powers[]`、`intents[]` | Power 或旋律附所属生物，数值 `[amount, display_amount]`，`k=2`。朝向作该 Power 的 Context，扎穿的公开计数用 `[arrow_count, hit_count]`，`k=2` 的专属投影。已亮出的攻击意图数值 `[damage_per_hit, hits]`，状态意图数值 `[status_count]`，其他意图由内容 ID 表示。 | `EncodeCreature`、`EncodeAttachedState` |
| `mechanics[]`、`orbs[]` | 场上使用对应机制时才生成星、球位、箭位 Token，分别为 `[stars]`、`[orb_capacity]`、`[arrow_capacity, arrows_available]`。每颗实际充能球用球 ID 和 `[slot, passive, evoke]`，`k=3`。 | 战斗 Global、`EncodeCombat` |
| `combat_cards[]` | 每个实例一条，Context 为手牌、抽牌堆、弃牌堆、消耗堆、出牌中。数值 `[energy_cost, energy_x, star_cost, star_x, upgrade, retain_this_turn, sly_this_turn, exhaust_next_play, replay, replay_this_turn, deck_backed]`，`k=11`。已知牌堆顶、实例成长分别加 `[known_draw_position]`、`[growth]` 投影。未知部分只保留组成和数量。 | `ReadCard`、`EmitCard` |
| `card_attachments[]` | 附魔 ID 加 `[amount, disabled]`，苦痛 ID 加 `[amount]`，实例定制类型 ID 加 `[a,b]`，有 rider 时再用 rider ID Token。均关联所属卡。 | 实例附加 ID、卡牌附属行 |
| `relics[]`、`potions[]` | 持有遗物 ID 加 `[used_up, wax, disabled, active]`，`k=4`。有显示计数时加 `[counter]`，有公开独立 HP 的遗物加 `[hp, max_hp]`。持有药水由 ID 和 Context 表示。 | `EncodeRelic`、`EncodePotion` |
| `selection?` | 仅当战斗内选牌时出现。界面 Token 取触发来源或提示 ID，保留附魔提示和 `[min, max, selected_count, can_cancel]`，`k=4`。待选卡引用实际卡牌 Token，已选卡有对应的界面 Context。 | `EncodeSelection`、`SELECT_CARD` 来源引用 |
| `strategic_path[]` | 每个节点一个 `MAPNODE:*` 内容 ID，使用当前节点或未来节点 Context 和相对距离。 | 采样器保留的完整已选路径 |

Combat 以战斗牌区作为当前卡牌状态。若战斗内选牌直接指向一个永久牌实例，则纳入该待选实例。普通出牌帧省略整副永久牌组的重复记录、地图 DAG、地图候选和房间资源页面。

## Resource Observation

Resource 的玩家状态直接取自持久资源字段。牌组记录逐实例保留，附魔和定制等永久修改随牌进入。公开格式中的生物行、能力、意图、格挡、能量和临时牌区归 Combat 专用。

| 字段和基数 | 内容 ID、Context 与动态字段 | 来源 |
| --- | --- | --- |
| `resource_state` × 1 | 角色 ID，Context 由当前决策类型与房间类型组成。`g0`、`g1` 的数值为 `[hp, max_hp, gold, ascension, floor, potion_capacity]`，`k=6`。`g2` 在末尾追加 `[hp_ratio, missing_hp, deck_size, upgraded_card_count]`，`k=10`。`hp_ratio` 保留原值，其余新增字段用 `log1p`。本 Token 作状态读出。另用内容 Token 表示幕及当前公开 Boss。 | `Global`、Boss 头字段、永久牌组 |
| `deck[]`、`card_attachments[]` | 牌 ID 和永久牌组 Context。每张牌有 `[upgrade]`，`k=1`。持久实例成长 `[growth]`、附魔 `[amount, disabled]`、持久定制 `[a,b]` 按实际存在添加，保留对应内容 ID 及 rider ID。界面上的牌沿用这些字段，换成奖励、卡包、商店或选牌 Context。 | `Zone.DECK` 和当前页面的公开卡牌行 |
| `relics[]`、`potions[]` | 每个持有遗物有 `[used_up, wax, disabled]`，`k=3`，另纳入跨房间有效的公开计数和独立 HP。每瓶药水用内容 ID，容量由状态 Token 给出。 | 持有资源行 |
| `Rewards`、`CardReward` | 金币奖励用奖励 ID 与 `[amount]`，`k=1`。遗物、药水和卡牌保留实际内容 ID。待打开的每组卡牌奖励用组 Token，公开展示的牌关联其组，正在选的一组使用选牌 Context。显示中的不可领取物品照常生成 Token，由合法候选决定能否领取。 | `RewardsDecision`、`CardRewardDecision`、公开奖励行 |
| `Bundle` | 每包一个 Token，每张公开展示的成员牌关联所属包。 | `BundleDecision` 的展示区域和候选包引用 |
| `Shop` | 在售卡牌、遗物、药水及删牌服务，Context 为商店货架。每条商品有 `[price]`，`k=1`。买不起或暂时无法买的已显示商品可参与状态 Attention。 | `Shown`、`Locked`、`BUY` 和公开价格字段 |
| `Event`、`RestSite`、`Treasure` | 事件选项保留 ID、`[locked, proceed]`，`k=2`，及实际显示的数值参数和提示物品。每个参数用抽象参数 ID + `[value]`，`k=1`，关联其选项。篝火选项和宝箱遗物按内容 ID、页面 Context 编码。 | `EncodeEventOption`、`RestDecision`、`TreasureDecision` |
| `CardSelect` | 页面 Token 取来源或提示 ID，动态字段 `[min, max, selected_count, can_cancel]`，`k=4`。选牌与已选角色由 Context 表示，参考当前公开实体实例。 | `EncodeSelection`、选牌候选 |
| `Minigame` | 棋盘 Token 用事件 ID 与 `[width, height, attempts_remaining]`，`k=3`。每个公开格子用 `[x,y]`，`k=2`，Context 区分已翻开空格、已翻开物品以及可选的未翻开格。物品 ID 只来自已翻开的格。未翻开格可由合法动作坐标生成。 | `EncodeSphere`、`MINIGAME_CELL` |
| `strategic_path[]` | 每个有效节点的类型 ID、路径 Context 和相对距离。 | 与 Combat 使用同一份已选路径数据，各自编码 |

## Map Observation

| 字段和基数 | 内容 ID、Context 与动态字段 | 来源 |
| --- | --- | --- |
| `map_state` × 1 | 角色 ID，基础数值为 `[hp, max_hp, gold, ascension, floor, potion_capacity, free_travel_uses]`。`extended_observation=true` 时加入 `hp_ratio`、`missing_hp`、`deck_size`、`upgraded_card_count`。最后一列为 `is_preplan`，先古遗物前为 1，正式选路为 0。总列数为 8 或 12。血量比例和预规划标记保留原值，缺失血量和牌组计数做 `log1p`。本 Token 作状态读出。当前幕和已公开的 Boss 用内容 Token。 | `Global`、Boss 头字段、地图规划元数据 |
| `deck[]`、`relics[]`、`potions[]` | 每张永久牌的 ID、升级及当前持久附属状态，每件遗物的 ID、跨房间计数和状态，每瓶药水的 ID。数值字段同 Resource 对应持有资源行，由 Map 自己的投影编码。 | 永久资源行 |
| `dag.nodes[]` | `node_id` 用于建图，`node_type_id` 用于 Embedding，`layer` 用于逆序 GNN。节点状态 Token 包含 `[layer, visited, selectable, current]`，`k=4`，公开任务 ID 关联节点。开局无当前节点时所有 `current` 均为假。 | `EncodeMap` |
| `dag.edges[]` | 永久后继边，包括强制 Boss 连线。飞靴额外边由规划器结合公开的剩余次数计算。 | `MapPaths.Children` |
| 合法首跳、最终 Boss 节点 ID 和飞靴次数 | 正式选路使用 `MAP_MOVE` 行。先古遗物前使用标为 `selectable` 的地图节点。两种规划都读取当前幕的最终 Boss 和飞靴次数。 | 格式 32 的候选行、地图区段及先古遗物头字段 |

Map 的完整动作由首跳真实 ID 和完整节点类型序列组成。每一步沿合法连线更新与前缀兼容的节点集合，双 Boss 路径保留两站。局部前瞻序列按候选归组，用节点类型和相对位置编码，归组后平均池化。第一次选择使用各首跳的 GNN 向量，后续类型候选使用兼容真实节点向量的均值。GNN 依据永久拓扑编码，训练时有梯度，采样缓存按参数版本失效。

## 完整战略路径交接

一次地图采样得到按时间顺序记录的虚拟选择，以及下一真实节点和完整路径。采样器执行 `step_map_node(next_node_id)` 后，以引擎返回的幕和当前位置确认生效。Combat 和 Resource 将选中的完整类型序列作为各自状态序列的一部分。例如选中 `[普通战斗, 商店, 精英, Boss]` 并进入普通战斗后，四个 Token 的相对距离为 `[0, 1, 2, 3]`。离开战斗后，在该房间处理奖励时仍使用同一条路径。进入最终 Boss 房间时可以只有距离 0 的 Boss Token。

先古遗物前的预规划直接把选中的节点类型序列交给 Resource，随后在正式地图决策用更新后的观测重新抽样。独立战斗或真实首跳与计划不匹配时，路径序列为空。真实节点 ID 保留在正式选路的计划记录中，用于确认当前位置与重建交接。Combat 和 Resource Encoder 接收节点类型和相对距离，完整路径的节点与游戏实体同层双向 Attention。各模型的位置 Embedding 覆盖引擎配置允许的最大完整路径长度。

## Tensor Shape 与 Mask

`m ∈ {c,r,m}` 对应 Combat、Resource、Map。每个批次有独立的 `B_m`、`T_m = max(本批状态 Token 数)`、`A_m = max(本批引擎候选行数)`、隐藏宽度 `D_m`。Combat 和 Resource 的 `T_m` 计入实际存在的战略路径节点。对 Map，批行对应规划步骤，`A_m` 是最大合法下一选择数。设局部路径总数为 `C`，最长局部路径为 `L`。

| 张量 | Shape 和 dtype | 含义 |
| --- | --- | --- |
| 各自的 `content_ids, type_ids, context_ids` | `[B_m,T_m]`，int64 | 角色专属序列。 |
| `relations` | `[N_links,3]`，int64 | 有所属关系的实体按批行、子实体位置和所属实体位置打包。 |
| 各自的 `state_tokens`、`token_valid` | `[B_m,T_m,D_m]`，float 和 `[B_m,T_m]`，bool | 状态 Token 和有效位置。第 0 位始终是本模型状态读出 Token。 |
| Combat、Resource 的 `distances, position_rows` | 各 `[N_path]`，int64 | 实际路径节点的相对距离和展平 Token 位置。空路径时 `N_path=0`。 |
| Combat、Resource 的 `action_kind, source_ref, target_ref` | 各 `[B_m,A_m]`，int64 | 动作类型、来源与目标的新 Token 位置。 |
| Resource 的替代选项 ID、小游戏候选工具 | 分别为 `[N_alt]`、`[N_cell_actions]`，int64，另有同形状的展平候选位置 | 替代选项以内容 ID 表示。两种工具使用不同嵌入，坐标来自候选引用的格子 Token。 |
| Map 的前缀和局部路径 | 前缀为 `[B_m, 最大前缀长]`，局部路径为 `[C,L]` | 两者都按节点类型编码，布尔掩码标出各自的有效位置。 |
| Map 的候选所属行和局部路径所属候选 | 候选索引为 `[合法选择总数]`，路径索引为 `[C]` | 用于聚合候选内的局部上下文，再把单个候选的 logit 回写到相应规划步。 |
| 各自的 `action_mask, logits, probabilities` | 各 `[B_m,A_m]`，bool 或 float32 | Combat 和 Resource 按引擎行排序，Map 按该步的下一位置候选排序。 |

`token_valid=True` 表示真实 Token。地图局部路径分块只限制单次 Transformer 批量。有效下一选择参与同一次 masked softmax，填充位概率为 0。确定性首跳执行与单候选虚拟步的策略概率为 1。

## 候选动作引用与评分

Tokenizer 构造 `source_instance_id → token_index` 的帧内索引，再映射候选引用。每个有意义的非空引用都应落到本模型的有效 Token。界面对象和持有对象即使同名也保留各自的索引。原本缺省的引用用 −1，gather 输出零向量。Mask 不通过内容 ID 或引用是否为空推断。

| 候选 | 引用方式 |
| --- | --- |
| Combat `PLAY_CARD`、`USE_POTION` | 来源是具体手牌或药水实例，目标是引擎已枚举的生物实例或缺省。相同卡牌 ID 指向不同手牌时，从不同 Token 取表示。 |
| Combat 或 Resource `SELECT_CARD` | 来源是具体待选卡。同一卡原本位于已有牌区时，复用其实例 Token，并追加选牌 Context。 |
| `END_TURN`、`CONFIRM_SELECTION`、`LEAVE`、`SKIP_RELIC` | 用动作类型和当前状态读出评分。确认时状态已包含选牌提示和已选实体。 |
| Resource `TAKE_REWARD`、`PICK_CARD_REWARD`、`CARD_REWARD_ALT`、`PICK_RELIC` | 来源指向奖励实体、整组卡牌奖励 Token、候选卡或宝箱遗物。无实体的卡牌奖励替代项使用动作类型和其内容 ID。 |
| Resource `PICK_BUNDLE` | 把引擎的包编号解析成整包 Token 引用。包内卡始终通过所属关系参与这条候选的表示。 |
| Resource `BUY`、`EVENT_OPTION`、`REST_OPTION` | 来源指向货架条目、事件选项或篝火选项。价格从货架条目读出。事件候选有引擎提供的提示物品时，以目标引用取其表示。 |
| Resource `USE_POTION`、`DISCARD_POTION`、`MINIGAME_CELL` | 药水用实际持有实例。小游戏用 `(x,y)` 解析同一个棋盘格 Token，工具嵌入区分两种动作。 |
| Map 虚拟选择和 `MAP_MOVE` | 首步按真实节点 ID 取 GNN 向量，后续按兼容真实节点取均值。各虚拟步使用前缀和该候选的合法局部前瞻，记录该步行号及概率。最终前缀是完整路径，引擎收到 `step_map_node(next_node_id)`。 |

Combat 和 Resource 可复用现有评分头实现，输入为动作嵌入、Attention 后的来源与目标向量，以及本模型状态读出。采样得到的原始候选行直接传给 `env.step(action_index)`。Map 的状态价值从采样前的状态读出计算。

## 生产端提供的附加字段

格式 32 用所属记录表示奖励牌的组归属，用 `EVENTPARAM:*` 记录事件选项显示的数值，并标记跨房间有效的遗物计数。Resource 从公开包区域和候选包索引重建卡包，从合法坐标重建 Crystal Sphere 的待选格。 [公开传输字段](observation-schema.md) · [引擎候选构造](../game-v0.114.0/engine/Sts2Headless/Engine/RunSession.cs)
