# ZeroDefect v0.114.0

本目录包含《Slay the Spire 2》v0.114.0 的 .NET 无头引擎、Python 环境和训练入口。

## 游戏资源准备

使用自备的 Steam v0.114.0 游戏文件和 .NET 9 SDK。Windows 上从仓库根目录运行以下 PowerShell 命令。自定义 Steam 库时修改 `$install`。脚本核对安装目录的 `release_info.json`，并在本地 `out/` 中准备程序集和本地化资源。

```powershell
$install = Join-Path ${env:ProgramFiles(x86)} 'Steam/steamapps/common/Slay the Spire 2'
$release = Get-Content (Join-Path $install 'release_info.json') -Raw | ConvertFrom-Json
if ($release.version -ne 'v0.114.0') { throw "Expected v0.114.0, found $($release.version)" }
$game = (New-Item -ItemType Directory -Force 'out/game/v0.114.0').FullName
Copy-Item -Path (Join-Path $install 'data_sts2_windows_x86_64/*') -Destination $game -Recurse -Force
python -X utf8 -I game-v0.114.0/tools/extract_pck.py (Join-Path $install 'SlayTheSpire2.pck') (Join-Path $game 'res') localization/eng/ localization/zhs/ localization/completion.json
```

Linux 使用对应 v0.114.0 安装中的游戏程序集目录，提取相同的本地化资源。MSBuild 默认使用 `~/.local/share/sls2/game/v0.114.0`，Windows 的 `~` 对应 `%USERPROFILE%`。构建时可以用 `-p:Sts2GameDir=<绝对路径>` 指定目录，运行时可用 `STS2_GAME_DIR` 指向另一份同版文件。

继续按 [AGENTS.md](../AGENTS.md#构建) 构建并运行本仓库测试。目录依赖和协议见 [架构文档](../docs/architecture.md)。
