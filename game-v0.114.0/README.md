# Code for game v0.114.0 (public beta of 2026-11-25)

Slay the Spire 2 v0.114.0 is a public-beta update released on 2026-11-25. Most of it reworks the Fool: a new card (Optimism), Twin Shot in place of Rapid Shot, and about forty reworked or rebalanced Fool cards and tarot cards. It also changes how damage is resolved and previewed. This folder is the top-level system of this repository (game v0.113.1) adapted to v0.114.0, for training and evaluation on the new version.

**No result of the upstream paper comes from this folder.** The paper's tables and corresponding releases are documented in the [upstream repository](https://github.com/hmty-CHEN/AlphaDefect-Public/tree/51b6ccba61d181740a040be0d76874a8f72ad544).

## What this folder is

The upstream release's top-level `engine/`, `python/` and `tools/`, plus the adaptation commits of the working repository's branch `game-v0.114.0` (2026-11-25; `02ff022c`, `b7c546d6`, `6a4ef8f0`, `db72c58a`, `a4c5481c`). Two kinds of files were left out:

- files that are not part of this release anyway (the livestream mod's `Entry.cs`, `python/play_live.py`);
- `engine/Sts2SimServe/`, because [sts2-sim](https://github.com/iRyougi/sts2-sim) has not been updated to v0.114.0.

The redactions of [NOTICE.md](../NOTICE.md) and the `PerfPatches.cs` stub are kept unchanged.

The adaptation records are in Chinese in [the upstream v0.114.0 notes](https://github.com/hmty-CHEN/AlphaDefect-Public/tree/51b6ccba61d181740a040be0d76874a8f72ad544/zh/%E6%B8%B8%E6%88%8F%E6%9B%B4%E6%96%B0v0.114.0).

| File | Content |
|---|---|
| `更新内容盘点.md` | every rule change from v0.113.1 to v0.114.0 with its place in the game code, including changes the patch notes do not mention, and a checklist for porting the update to sts2-sim |
| `适配报告.md` | how the engine was adapted, the checks and their numbers, open questions |
| `影响评估.md` | the generated impact report: content-catalog changes field by field, game classes the engine references |
| `附件/逻辑文件差异_v0.113.1至v0.114.0.tsv` | the list of changed game-logic files |

## What changed in the code

- **Game interfaces.** Three members the engine used were removed from the game: `ArrowStatus.Destroyed`, `MelodyCmd.MelodyCardsPlayedThisTurn` and `FreeCardPower`. The engine no longer uses them; the Fool's combat counter for destroyed arrows is now always 0.
- **Vocabulary and catalog.** `CARD.OPTIMISM` and `CARD.TWIN_SHOT` are appended (2,557 → 2,559 entries; old IDs unchanged), and `engine/catalog/v0.114.0/catalog.json` is added. Twin Shot is aliased to Rapid Shot's ID. Its `OnPlay` is identical to Rapid Shot's; only the numbers and the rarity changed, and the game's own save migration renames one to the other. Released networks therefore keep their embedding for it.
- **Fool rules written into the observation.** Several observation features compute what a play gains, such as candidate features 12 and 13 (energy gained, cards entering the hand). They follow the new rules in both the format-26/27 path (`Gains26.cs`) and the format-29 path (`Gains29.cs`, `Knap29.cs`). The rules concerned are Vitriol, Florescence, Trick Shot, Arrow Stab, Quietus, The Fool, Optimism, Cho Chorus with Wah Blast, Ki Verse, Self Deprecate and The Hierophant.
- **Damage preview.** The game's targeted damage preview now already includes block and HP-loss hooks (Hardened Shell, Hard to Kill, Slippery, The Boot). The observation treats single-hit damage as the value before those hooks and applies them itself. `Engine/Obs/RawPreview.cs` therefore keeps the preview at the v0.113.1 basis while frames are encoded. Hard to Kill changed from a damage cap to an HP-loss cap; the observation applies the cap at the v0.113.1 basis wherever it computes single-hit damage.
- **Removed IDs in old data.** Player snapshots and deck specs that still contain `RAPID_SHOT` are renamed through the game's own migration tables (`Snapshot.cs`, `CombatSpec.cs`). Before this fix, such decks failed to reset, and snapshots silently turned the card into `DEPRECATED_CARD`.
- **Loading checkpoints trained on v0.113.x.** The content prior grows from 1,195 to 1,196 columns. `content.legacy_catalogs()` now tries every older catalog in `engine/catalog/`, so all loaders realign the columns by feature name. Before, most loaders only padded zero columns at the end, which misaligned the columns without an error.

Frame layouts and format numbers are unchanged.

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

## Upstream checks

The comparison used the upstream top-level engine built for v0.113.1. The upstream `适配报告.md` records the results and remaining differences.

| Check | Result |
|---|---|
| Build | 0 errors; the same four nullable-reference warnings as v0.113.1 |
| `selfcheck 3` | compatibility layer 184 entries (61 patches), none missing; smoke test, 20 runs per character including format-29 frames: no exceptions, no stalls, no out-of-vocabulary keys |
| Byte-for-byte frames against the v0.113.1 engine in fights whose rules did not change (same seeds and actions; Slippery, Hardened Shell, Hard to Kill; Ironclad in format 29, Necrobinder in format 28, Silent, Defect) | 3,216 frames in five settings, 0 differ |
| Fool, candidate features 12/13 against what actually happened (`tools/obs113/gains26_probe.py`, 200 fights) | feature 12: 52/52 relevant steps agree; feature 13: 451/458 in format 27 and in format 29 (v0.113.1 engine on v0.113.1: 465/475; v0.114.0 before the observation fixes: 400/476). The remaining 7 are random effects (The Hermit, Wheel of Fortune, The Devil, The Fool), Repeat Shot with X = 0, and Optimism, where the probe counts the net hand change |
| Fool, damage, kill and block predictions against what actually happened (`tools/obs113/pred_probe.py`, 300 fights) | 14,772 of 14,867 predictions agree (99.36%); end-of-turn damage forecast 2,040 of 2,044 |
| Fool, gold and red card glow (`tools/obs113/glow27_probe.py`, 60 fights) | 0 disagreements |
| State cloning, round trip (`clone-test roundtrip`) | 60 fights (1,280 frames) and 24 runs (1,400 frames), 0 differ |
| Loading the Fool's `weights-v5` network | content prior realigned (1,190 of 1,195 columns matched, 6 new columns zero); the same result with and without the stored feature names |

In the working repository, the same changes on its newest line also passed the full state-cloning acceptance and a whole-run smoke test. The numbers are in `适配报告.md`.
