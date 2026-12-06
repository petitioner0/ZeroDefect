"""生成本地评测种子池，并从中均匀抽取评测子集。

    python game-v0.114.0/tools/seed_pool.py --name P1 --out out/seed_pool.json
"""
from __future__ import annotations

import argparse
import json
import secrets
import time
from pathlib import Path

ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
OLD_PREFIXES = ("RT", "HO", "TEST", "EVAL")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="池名，评测与复测按它分口径")
    ap.add_argument("--n", type=int, default=1000, help="复测种子数")
    ap.add_argument("--eval", type=int, default=384, help="其中给常规评测的种子数")
    ap.add_argument("--length", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = secrets.SystemRandom()
    seeds: list[str] = []
    while len(seeds) < a.n:
        s = "".join(secrets.choice(ALPHABET) for _ in range(a.length))
        if s not in seeds and not s.startswith(OLD_PREFIXES):     # 与旧的序号种子不会撞名，以防万一仍排除
            seeds.append(s)
    pick = set(rng.sample(range(a.n), a.eval))
    out = {"name": a.name, "created": time.strftime("%F %T %z"), "seeds": seeds, "eval": [s for i, s in enumerate(seeds) if i in pick],
           "note": f"{a.n} 个互不相同的 {a.length} 位种子（字母表 {ALPHABET}）。从中不放回均匀抽取 {a.eval} 个作为 eval。"}
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"种子池 {a.name}：{a.n} 个，其中评测 {a.eval} 个 → {a.out}")


if __name__ == "__main__":
    main()
