# ZeroDefect 仓库指南

本仓库以《Slay the Spire 2》v0.114.0 为唯一受支持的游戏版本。先读取 [基础设施架构](docs/architecture.md)，再沿实际入口追踪改动。代码来源与许可见 [NOTICE.md](NOTICE.md)。

## 目录与边界

- `game-v0.114.0/engine/Sts2Headless/` 是 .NET 9 无头主机。游戏状态、合法动作、状态推进和观测编码在 C# 侧。
- `game-v0.114.0/engine/catalog/` 提供词表、别名、自动领取遗物名单和版本化内容目录。保持词表 ID 稳定。当前内容目录为 `v0.114.0/catalog.json`。
- `game-v0.114.0/python/sts2env/` 管理子进程和二进制观测解码。每个子进程运行一个会话，`step` 使用本帧合法候选的行号。
- `game-v0.114.0/python/sts2rl/` 持有特征、采样、模型、训练和评测。Combat 和 Resource 的训练入口见 [双模型训练实验](docs/dual-routed-experiments.md)。奖励塑形属于训练层。
- `game-v0.114.0/tools/` 放资源提取、测试、基准和本地训练辅助工具。
- `docs/` 放本仓库文档。`out/`、`.venv/`、`bin/` 和 `obj/` 为本地文件。

双模型的检查点评估、独立评估和诊断指标统一在 [evaluate_routed.py](game-v0.114.0/python/evaluate_routed.py) 中维护。需要新增或调整指标时直接修改这个文件。评估产物放在 `out/`。

安排训练、调整训练配置或安排独立评估时，在 [训练记录](docs/training-history.md) 文末按时间追加计划。按 Combat 和 Resource 分别记录训练代号、检查点版本、优化器步数和可核实的训练样本数。每个模型的首次从头初始化为 `g0`，之后每次从头初始化时仅该模型的代号加一，版本、优化器步数和样本数从零计。续训、继承已有权重的分支和冻结都沿用源模型的代号，冻结模型沿用源检查点计数。完成后追加各模型的实际结束检查点、计数、运行状态和产物路径。表现数据保存在训练日志、评估报告和诊断产物中。

开始远端训练时，在本机用 `game-v0.114.0/tools/sync_remote_checkpoint.py --watch` 监看实际服务器的百万步快照目录。每达到 100 万个累计训练交互并保存快照，回传到 `out/checkpoints/remote-fallback.pt`。完整下载后替换上一份，切换服务器时绑定新训练的 SSH 地址和快照目录。参见 [检查点回传](docs/routed-experiments.md#远端检查点回传)。

## Runpod 持久化存储

在 Runpod 上，`/workspace` 是持久化目录，其余目录均按临时目录处理。将项目代码、游戏资源、训练数据、模型权重、检查点和需要保留的日志放在 `/workspace` 下，并将训练输出路径指向该目录。

## 构建

需要 .NET 9 SDK、Python 和自备的 v0.114.0 游戏文件。核心环境实测为 Windows x64、Python 3.11.2。先按 [游戏资源准备](game-v0.114.0/README.md#游戏资源准备) 核对游戏版本、复制程序集和提取本地化资源。

从仓库根目录运行以下 PowerShell 命令。若已使用默认游戏目录，可省略 `-p:Sts2GameDir`。

```powershell
$game = (Resolve-Path 'out/game/v0.114.0').Path
$proj = 'game-v0.114.0/engine/Sts2Headless/Sts2Headless.csproj'
dotnet build $proj -c Release "-p:Sts2GameDir=$game"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy
```

环境冒烟只需 NumPy。训练和模型验证另需 PyTorch。移动工作区后重新构建，Release 的 `runtimeconfig.json` 记录了编译时的游戏目录和词表路径。

## 测试

```powershell
$dll = 'game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
dotnet $dll selfcheck 3
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/tools/smoke_env.py
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/bench_random.py 2 2 combat
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/python/bench_async.py 2 2 combat
.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/tools/clone/env_fork_demo.py --dll $dll --episodes 2 --k 2 --m 4
```

第一项检查游戏程序集的兼容性和六个角色的观测编码。第二项验证整局和单场战斗的 reset、合法动作、step、词表一致性及双进程异步收发。两个基准用随机合法动作检查并行采样。最后一项对比分叉前后观测。

修改传输协议时同时核对 C# `Server.cs`、`Engine/Observation.cs` 和 Python `sts2env/protocol.py`。基础设施改动应保持游戏规则、候选顺序及训练算法的语义。游戏程序集、提取的资源和模型权重应留在本地。

双模型的真实引擎回归测试使用 `.\.venv\Scripts\python.exe -X utf8 -I game-v0.114.0/tools/test_dual_routed.py`。用 `--migration` 附加源和目标检查点路径可逐项校验 Combat 参数与 Adam 状态。
