"""从当前内容目录构造局面分叉测试的战斗配置。"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from sts2env.gamever import catalog_path  # noqa: E402
from sts2rl.curriculum import STARTING_DECK  # noqa: E402


def catalog() -> list[dict]:
    return json.loads(catalog_path().read_text(encoding="utf-8"))["entities"]


ACT_INDEX = {"ACT.OVERGROWTH": 0, "ACT.UNDERDOCKS": 0, "ACT.HIVE": 1, "ACT.GLORY": 2}


def encounters() -> list[tuple[str, int]]:
    """按幕和内容 ID 顺序列出常规遭遇。"""
    ents = catalog()
    out = []
    for act_key in ("ACT.OVERGROWTH", "ACT.UNDERDOCKS", "ACT.HIVE", "ACT.GLORY"):
        act = next(e for e in ents if e["key"] == act_key)
        for ref in sorted(s[4:] for s in act["signature"] if s.startswith("ref:ENCOUNTER.")):
            out.append((ref[len("ENCOUNTER."):], ACT_INDEX[act_key]))
    return out


def load_pools(char: str) -> dict:
    """读取该角色可用的牌、遗物与药水。"""
    ents = catalog()
    cards = [e["key"][5:] for e in ents if e["category"] == "CARD" and e.get("pool") in (f"{char}_CARD_POOL", "COLORLESS_CARD_POOL")
             and e.get("rarity") not in ("Basic", "Ancient", "Token")]
    relics = [e["key"][6:] for e in ents if e["category"] == "RELIC" and e.get("pool") in ("SHARED_RELIC_POOL", f"{char}_RELIC_POOL")]
    potions = [e["key"][7:] for e in ents if e["category"] == "POTION" and set(e.get("pools", [])) & {"SHARED_POTION_POOL", f"{char}_POTION_POOL"}]
    return {"cards": sorted(cards), "relics": sorted(relics), "potions": sorted(potions), "char": char}


def random_loadout(rng: random.Random, pools: dict) -> dict:
    """在 A10 初始牌组上添加随机卡牌、遗物和药水。"""
    starter = [*STARTING_DECK[pools["char"]], "ASCENDERS_BANE"]
    deck = [{"id": c, "upgrades": 0} for c in starter]
    for _ in range(rng.randint(5, 15)):
        deck.append({"id": rng.choice(pools["cards"]), "upgrades": 1 if rng.random() < 0.3 else 0})
    return {"deck": deck, "relics": rng.sample(pools["relics"], rng.randint(0, 4)),
            "potions": [rng.choice(pools["potions"]) for _ in range(rng.randint(0, 2))]}


def combat_spec(i: int, char: str) -> dict:
    encs = encounters()
    enc, act = encs[i % len(encs)]
    return {"character": char, "ascension": 10, "seed": f"RD{i}", "act": act, "encounter": enc,
            **random_loadout(random.Random(f"deck{i}"), load_pools(char))}
