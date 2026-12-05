"""从 engine/game_version.txt 读取当前游戏版本和默认目录。"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def game_version() -> str:
    path = REPO / "engine" / "game_version.txt"
    version = path.read_text(encoding="utf-8").strip()
    if not version:
        raise ValueError(f"游戏版本文件为空：{path}")
    return version


GAME_VERSION = game_version()


def catalog_path(version: str | None = None) -> Path:
    """内容目录 engine/catalog/<版本>/catalog.json。"""
    return REPO / "engine" / "catalog" / (version or GAME_VERSION) / "catalog.json"


def game_dir(version: str | None = None) -> Path:
    """游戏程序集与资源（从安装目录复制，不入库）。"""
    return Path.home() / ".local/share/sls2/game" / (version or GAME_VERSION)


def localization_dir(lang: str = "zhs", version: str | None = None) -> Path:
    """游戏自带的本地化文本（res/localization/<语言>）。"""
    return game_dir(version) / "res" / "localization" / lang
