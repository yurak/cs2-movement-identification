#!/usr/bin/env python3
"""Звірка перекачаних з HLTV демок з реєстром за sha256.

Реєстр (data/registry/demos.csv) зберігає sha256 і розмір кожної демки, на якій
рахувалась стаття. Після повторного завантаження цей скрипт:
  * рахує sha256 кожного data/raw/*.dem;
  * якщо хеш є в реєстрі, а ім'я файлу інше — перейменовує в demo_id з реєстру
    (fetch_demos називає файл за порядком команд у таргеті, а реєстр інколи
    має зворотний: faze-vs-vitality проти vitality-vs-faze);
  * друкує, яких демок реєстру ще бракує і які файли в реєстрі не значаться
    (інший хеш — HLTV міг перепакувати архів, — їх не чіпає).

    .venv/bin/python article5_movement/collection/verify_restore.py            # лише звіт
    .venv/bin/python article5_movement/collection/verify_restore.py --rename   # і перейменувати
"""
from __future__ import annotations

import argparse, csv, hashlib, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REG = ROOT / "data" / "registry" / "demos.csv"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rename", action="store_true", help="перейменувати збіги в demo_id реєстру")
    ap.add_argument("--context", default="tournament", help="які демки реєстру очікуються")
    args = ap.parse_args()

    reg = [r for r in csv.DictReader(REG.open()) if r["context"] == args.context]
    by_hash = {r["sha256"]: r for r in reg}

    ok, renamed, unknown = [], [], []
    for p in sorted(RAW.glob("*.dem")):
        h = sha256(p)
        r = by_hash.get(h)
        if not r:
            unknown.append((p.name, p.stat().st_size))
            continue
        want = RAW / f"{r['demo_id']}.dem"
        if p != want:
            if want.exists():
                print(f"!! {p.name}: хеш = {r['demo_id']}, але {want.name} уже існує — пропускаю")
                continue
            if args.rename:
                p.rename(want)
            renamed.append((p.name, want.name))
        ok.append(r["demo_id"])

    have = set(ok)
    missing = [r["demo_id"] for r in reg if r["demo_id"] not in have]

    print(f"збіг з реєстром за sha256: {len(have)}/{len(reg)}")
    for a, b in renamed:
        print(f"  {'перейменовано' if args.rename else 'треба перейменувати'}: {a} -> {b}")
    if unknown:
        print(f"файли, яких немає в реєстрі (інший хеш): {len(unknown)}")
        for n, s in unknown:
            print(f"  {n}  {s/1e6:.1f} МБ")
    print(f"ще бракує: {len(missing)}")
    for m in missing:
        print(f"  {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
