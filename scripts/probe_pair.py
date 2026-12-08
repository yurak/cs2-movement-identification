#!/usr/bin/env python3
"""Разова проба поза когортою: чи розрізняє чиста локомоція двох FACEIT-гравців.

Дані — data/probe/feats.parquet (features.build по data/probe/*/ticks/), у
статтю не входять. Канал і нормалізація — як в ablate_channel.py: KEYDYN +
MICRO без бойових ознак, z-оцінка в межах матчу (демки).

Три тести, усі leave-one-demo-out (профіль «еталона» — з решти демок людини):
  T1 ранг у лобі      — де опиниться людина серед 10 гравців схованої демки;
  T2 свій чи чужий    — до чийого еталона ближчий профіль у схованій демці;
  T3 те саме в LDA    — простір, навчений на 108 про-демках когорти (32 гравці),
                        яких проба не бачила; тест на перенос метрики.

    /usr/bin/python3 scripts/probe_pair.py
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A
from ablate_channel import COMBAT_COUPLED

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "data" / "probe"
COHORT = ROOT / "outputs" / "runs" / "2026-09-16_n108_core" / "features_core.parquet"
from probe_people import P1_SID, P2_SID, PEOPLE  # noqa: E402  (нікнейми й steamid — лише локально)


def load_cohort() -> pd.DataFrame:
    """Когорта для навчання LDA-проєкції частин II–III — ЛИШЕ професійні гравці.

    Виправлення 02.11.2026: прогін 2026-09-16_n108_core містить і платформні демо-записи
    (FACEIT), серед них 5 ігор учасника P1 та ще двох аматорів. Проєкція, навчена на них,
    «знала» P1, а стаття стверджує, що дані аматорів у навчанні участі не брали. Тому
    платформні демо-записи вилучаються, і разом із ними — гравці, що мали лише їх."""
    c = pd.read_parquet(COHORT)
    return c[~c["demo"].str.contains("platform")].copy()


def prep(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df[df["secs_alive"] >= A.MIN_SECS].copy()
    df[cols] = df[cols].apply(lambda s: s.fillna(s.median()))
    df[cols] = df.groupby("demo")[cols].transform(
        lambda s: (s - s.mean()) / (s.std() + 1e-9))
    return df


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def run(df: pd.DataFrame, cols: list[str], proj=None) -> tuple[list[dict], dict]:
    Z = df[cols].to_numpy()
    if proj is not None:
        Z = proj.transform(Z)
    df = df.assign(_i=np.arange(len(df)))
    prof = lambda m: Z[df.loc[m, "_i"].to_numpy()].mean(axis=0)
    sid = df["steamid"].astype("int64")
    rows, gen, imp = [], [], []
    for who_sid, who in PEOPLE.items():
        other_sid = next(s for s in PEOPLE if s != who_sid)
        demos = sorted(df.loc[sid == who_sid, "demo"].unique())
        for d in demos:
            enroll = prof((sid == who_sid) & (df["demo"] != d))
            other = prof(sid == other_sid)              # чужий еталон: усі його демки
            lobby = df.loc[df["demo"] == d, "steamid"].astype("int64").unique()
            sims = {s: cos(prof((sid == s) & (df["demo"] == d)), enroll) for s in lobby}
            order = sorted(sims, key=sims.get, reverse=True)
            probe = prof((sid == who_sid) & (df["demo"] == d))
            gen.append(sims[who_sid])
            imp += [v for s, v in sims.items() if s != who_sid]
            rows.append({"who": who, "demo": d[:8], "lobby": len(lobby),
                         "rank": order.index(who_sid) + 1,
                         "sim_self": sims[who_sid],
                         "sim_best_other": max(v for s, v in sims.items() if s != who_sid),
                         "to_own": cos(probe, enroll), "to_other": cos(probe, other),
                         "own_wins": cos(probe, enroll) > cos(probe, other)})
    auc = roc_auc_score([1] * len(gen) + [0] * len(imp), gen + imp)
    return rows, {"auc_lobby": auc, "n_gen": len(gen), "n_imp": len(imp)}


def report(tag: str, rows: list[dict], s: dict) -> dict:
    t = pd.DataFrame(rows)
    print(f"\n=== {tag} ===")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    # p для рангу: імовірність отримати такий сумарний ранг випадково
    rng = np.random.default_rng(0)
    obs = t["rank"].sum()
    sim = np.array([sum(rng.integers(1, n + 1) for n in t["lobby"]) for _ in range(20000)])
    p = float((sim <= obs).mean())
    out = {"mean_rank": float(t["rank"].mean()), "top1": int((t["rank"] == 1).sum()),
           "n": len(t), "p_rank": p, "own_wins": int(t["own_wins"].sum()), **s}
    print(f"середній ранг {out['mean_rank']:.2f} (випадково ~5.5), топ-1 {out['top1']}/{out['n']}, "
          f"p={p:.4f}; свій ближчий за чужого {out['own_wins']}/{out['n']}; "
          f"AUC свій-vs-лобі {s['auc_lobby']:.3f}")
    return out


def cross_venue(df: pd.DataFrame, cols: list[str], reg: pd.DataFrame,
                who_sid: int, other_sid: int, proj=None) -> list[dict]:
    """Еталон з демок одного місця гри, перевірка на демках іншого — і навпаки.
    Відповідає на питання «людина чи клавіатура»: залізо між еталоном і тестом
    різне, тож збіг не можна пояснити самим пристроєм."""
    Z = df[cols].to_numpy() if proj is None else proj.transform(df[cols].to_numpy())
    sid = df["steamid"].astype("int64").to_numpy()
    dem = df["demo"].to_numpy()
    prof = lambda m: Z[m].mean(axis=0)
    mine = reg[reg["steamid"] == who_sid]
    rows = []
    for venue in sorted(mine["venue"].unique()):
        test = set(mine.loc[mine["venue"] == venue, "demo_id"])
        enroll = set(mine["demo_id"]) - test
        e = prof((sid == who_sid) & np.isin(dem, list(enroll)))
        other = prof(sid == other_sid)
        for d in sorted(test):
            lobby = np.unique(sid[dem == d])
            sims = {s: cos(prof((sid == s) & (dem == d)), e) for s in lobby}
            order = sorted(sims, key=sims.get, reverse=True)
            probe = prof((sid == who_sid) & (dem == d))
            rows.append({"enroll": "+".join(sorted(mine.loc[mine["demo_id"].isin(enroll), "venue"].unique())),
                         "test": venue, "demo": d[:8], "lobby": len(lobby),
                         "rank": order.index(who_sid) + 1, "sim_self": sims[who_sid],
                         "sim_best_other": max(v for s, v in sims.items() if s != who_sid),
                         "to_own": cos(probe, e), "to_other": cos(probe, other),
                         "own_wins": cos(probe, e) > cos(probe, other)})
    return rows


def pair_sep(df: pd.DataFrame, cols: list[str], reg: pd.DataFrame, demos: set[str],
             label=None) -> dict:
    """Наскільки розділяються ДВОЄ людей — без решти лобі.
    Рівень демки: профілі двох ігор однієї людини проти пар «гра A — гра B» (AUC).
    Рівень раунду: LDA на двох класах, leave-one-demo-out, частка вірних раундів
    і голос більшості за демку."""
    sid = df["steamid"].astype("int64")
    d = df[sid.isin(PEOPLE) & df["demo"].isin(demos)].copy()
    # label: за замовчуванням клас = людина; інакше функція від рядків d
    d["who"] = d["steamid"].astype("int64").map(PEOPLE) if label is None else label(d)
    prof = d.groupby(["demo", "who"])[cols].mean()
    keys = list(prof.index)
    gen, imp = [], []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            s = cos(prof.iloc[i].to_numpy(), prof.iloc[j].to_numpy())
            (gen if keys[i][1] == keys[j][1] else imp).append(s)
    per_demo = []
    for dm in sorted(d["demo"].unique()):
        tr, te = d[d["demo"] != dm], d[d["demo"] == dm]
        if tr["who"].nunique() < 2:
            continue
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        pred = clf.fit(tr[cols].to_numpy(), tr["who"].to_numpy()).predict(te[cols].to_numpy())
        truth = te["who"].iloc[0]
        acc = float((pred == truth).mean())
        per_demo.append({"demo": dm[:8], "who": truth, "rounds": len(te),
                         "round_acc": acc, "demo_vote_ok": acc > 0.5})
    t = pd.DataFrame(per_demo)
    return {"auc_demo_pairs": roc_auc_score([1] * len(gen) + [0] * len(imp), gen + imp),
            "n_gen": len(gen), "n_imp": len(imp),
            "gen_mean": float(np.mean(gen)), "imp_mean": float(np.mean(imp)),
            "round_acc": float((t["round_acc"] * t["rounds"]).sum() / t["rounds"].sum()),
            "demo_vote": f"{int(t['demo_vote_ok'].sum())}/{len(t)}",
            "per_demo": per_demo}


def main() -> int:
    raw = pd.read_parquet(PROBE / "feats.parquet")
    reg = pd.read_csv(PROBE / "demos.csv")
    cohort = load_cohort()
    cols = [c for c in A.KEYDYN + A.MICRO if c not in COMBAT_COUPLED
            and c in raw.columns and c in cohort.columns]
    df = prep(raw, cols)
    df = df[[c for c in df.columns if df[c].notna().all() or c not in cols]]
    cols = [c for c in cols if df[c].std() > 0]
    print(f"канал: чиста локомоція, {len(cols)} ознак; раундів у пробі {len(df)}")

    # T1-T3 — на початковій шістці (кожен на своєму залізі), як у першому прогоні
    p1, p2 = P1_SID, P2_SID
    home_p1 = set(reg.loc[(reg["steamid"] == p1) & (reg["venue"] == "home"), "demo_id"])
    base = df[~df["demo"].isin(home_p1)]
    res = {"n_features": len(cols)}
    res["raw"] = report("T1/T2: z-простір локомоції", *run(base, cols))

    c = prep(cohort, cols)
    lda = LinearDiscriminantAnalysis().fit(c[cols].to_numpy(), c["player"].to_numpy())
    res["lda_cohort"] = report(
        f"T3: LDA з когорти ({c['player'].nunique()} про-гравців, {c['demo'].nunique()} демок)",
        *run(base, cols, lda))

    # T4 — клуб проти дому, по каналах: чи тримається саме клавіатурна частина
    if home_p1:
        micro_clean = [x for x in cols if x in A.MICRO]
        keydyn = [x for x in cols if x in A.KEYDYN]
        res["cross_venue"] = {}
        for tag, cc, proj in [("loco", cols, None), ("loco_lda", cols, lda),
                              ("keydyn", keydyn, None), ("micro_clean", micro_clean, None)]:
            t = pd.DataFrame(cross_venue(df, cc, reg, p1, p2,
                                         proj if tag != "loco_lda" else lda))
            print(f"\n=== T4 клуб↔дім, канал {tag} ({len(cc)} ознак) ===")
            print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
            res["cross_venue"][tag] = t.to_dict(orient="records")

    # T5 — лише двоє людей, без лобі; «дім-дім» знімає підказку від заліза
    home = set(reg.loc[reg["venue"] == "home", "demo_id"])
    micro_clean = [x for x in cols if x in A.MICRO]
    keydyn = [x for x in cols if x in A.KEYDYN]
    res["pair"] = {}
    for scope, demos in [("all", set(reg["demo_id"])), ("home_only", home)]:
        for tag, cc in [("loco", cols), ("micro_clean", micro_clean), ("keydyn", keydyn)]:
            r = pair_sep(df, cc, reg, demos)
            res["pair"][f"{scope}/{tag}"] = r
            print(f"\n=== T5 {scope}, канал {tag}: AUC пар демок {r['auc_demo_pairs']:.3f} "
                  f"(свій {r['gen_mean']:.2f} / чужий {r['imp_mean']:.2f}, "
                  f"{r['n_gen']}+{r['n_imp']} пар); раундів вірно {r['round_acc']:.3f}; "
                  f"демок за більшістю {r['demo_vote']}")
            if tag == "loco":
                print(pd.DataFrame(r["per_demo"]).to_string(index=False,
                                                           float_format=lambda x: f"{x:.3f}"))

    # T6 — та сама людина, клас = місце гри: чи видно залізо в русі
    venue = reg.set_index("demo_id")["venue"]
    mine = set(reg.loc[reg["steamid"] == p1, "demo_id"])
    for tag, cc in [("loco", cols), ("micro_clean", micro_clean), ("keydyn", keydyn)]:
        r = pair_sep(df[df["steamid"].astype("int64") == p1], cc, reg, mine,
                     label=lambda x: x["demo"].map(venue))
        res["pair"][f"venue_p1/{tag}"] = r
        print(f"\n=== T6 P1 дім vs клуб, канал {tag}: AUC пар демок {r['auc_demo_pairs']:.3f} "
              f"(те саме місце {r['gen_mean']:.2f} / різне {r['imp_mean']:.2f}, "
              f"{r['n_gen']}+{r['n_imp']} пар); раундів вірно {r['round_acc']:.3f}; "
              f"демок за більшістю {r['demo_vote']}")
        if tag == "loco":
            print(pd.DataFrame(r["per_demo"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    out = PROBE / "probe_result.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
