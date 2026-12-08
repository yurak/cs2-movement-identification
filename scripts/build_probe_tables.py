#!/usr/bin/env python3
"""Анонімізовані таблиці розділу «Перевірка на аматорських даних».

Сирі дані проби (data/probe/) лежать поза git і містять ніки та id матчів.
Сюди, в outputs/paper/tables/, потрапляє лише анонімне: учасники P1/P2,
місця «дім / клуб А / клуб Б», ігри G01..G15 у порядку додавання, мапа. Без
steamid, ніків, id демок FACEIT і назв клубів — за ними матч знаходиться.

Людина визначається колонкою played_by (хто грав насправді), а не акаунтом:
5 ігор на акаунті P2 зіграв P1.

  T12  ідентифікація в лобі: кожна гра проти еталона людини з її інших ігор
  T13  зміна заліза: еталон з одних місць гри, тест на іншому (по каналах)
  T14  сліпий тест узгодженості акаунта P2 (вердикти зафіксованого правила)
  T15  точність першої кулі з гвинтівки за учасником і місцем
+ numbers_probe.json — скаляри для тексту.

    /usr/bin/python3 scripts/build_probe_tables.py
"""
from __future__ import annotations

import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A
from ablate_channel import COMBAT_COUPLED
from probe_pair import COHORT, load_cohort, prep
from probe_people import P1_SID, P2_SID, P1_NICK, P2_NICK, CLUB_A, CLUB_B, PEOPLE, PART, VERDICT  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "data" / "probe"
OUT = ROOT / "outputs" / "paper"
VENUE = {"home": "дім", CLUB_A: "клуб А", CLUB_B: "клуб Б"}   # PART — з probe_people


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def main() -> int:
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(PROBE / "demos.csv")
    reg["game"] = [f"G{i + 1:02d}" for i in range(len(reg))]
    reg["P"] = reg["played_by"].map(PART)
    reg["acct"] = reg["who"].map(PART)
    reg["place"] = reg["venue"].map(VENUE)
    reg["mapname"] = reg["map"]          # повна назва (de_dust2), як у тексті — рецензія v0.5, Р4-m6
    R = reg.set_index("demo_id")

    raw = pd.read_parquet(PROBE / "feats.parquet")
    co = load_cohort()
    cols = [c for c in A.KEYDYN + A.MICRO if c not in COMBAT_COUPLED
            and c in raw.columns and c in co.columns]
    df = prep(raw, cols)
    cols = [c for c in cols if df[c].std() > 0]
    cz = prep(co, cols)
    lda = LinearDiscriminantAnalysis().fit(cz[cols].to_numpy(), cz["player"].to_numpy())
    micro = [c for c in cols if c in A.MICRO]
    keyd = [c for c in cols if c in A.KEYDYN]
    chans = {"loco": (cols, None), "loco_lda": (cols, lda), "micro_clean": (micro, None),
             "keydyn": (keyd, None)}

    # слот учасника в кожній грі: акаунт, з якого грав (steamid з реєстру)
    df["sid"] = df["steamid"].astype("int64")
    slot = {d: int(R.loc[d, "steamid"]) for d in R.index}
    df["person"] = [R.loc[d, "P"] if (d in slot and s == slot[d]) else None
                    for d, s in zip(df["demo"], df["sid"])]

    def lobby_scores(ch, test, enroll_games, person):
        cc, pj = chans[ch]
        X = df[cc].to_numpy() if pj is None else pj.transform(df[cc].to_numpy())
        m_en = ((df["person"] == person) & df["demo"].isin(enroll_games)).to_numpy()
        e = unit(X[m_en].mean(0))
        lob = pd.DataFrame(X[(df["demo"] == test).to_numpy()],
                           index=df.loc[df["demo"] == test, "sid"].to_numpy()).groupby(level=0).mean()
        s = pd.Series(unit(lob.to_numpy()) @ e, index=lob.index)
        me = slot[test]
        return s, me

    nums = {}
    # --- T12: ідентифікація в лобі, leave-one-game-out у межах людини ---
    rows, gen, imp = [], [], []
    for d in R.index:
        p = R.loc[d, "P"]
        others = [x for x in R.index if R.loc[x, "P"] == p and x != d]
        r = {"гра": R.loc[d, "game"], "учасник": p, "акаунт": R.loc[d, "acct"],
             "місце": R.loc[d, "place"], "мапа": R.loc[d, "mapname"]}
        for ch in ["loco", "loco_lda"]:
            s, me = lobby_scores(ch, d, others, p)
            r[f"місце_в_лобі_{ch}"] = int((s > s[me]).sum() + 1)
            r[f"схожість_{ch}"] = round(float(s[me]), 3)
            if ch == "loco":
                gen.append(float(s[me]))
                imp += [float(v) for k, v in s.items() if k != me]
        rows.append(r)
    t12 = pd.DataFrame(rows)
    t12.to_csv(OUT / "tables" / "T12_probe_lobby.csv", index=False)
    for ch in ["loco", "loco_lda"]:
        k = f"місце_в_лобі_{ch}"
        nums[f"t12_{ch}_top1"] = int((t12[k] == 1).sum())
        nums[f"t12_{ch}_mean_rank"] = round(float(t12[k].mean()), 2)
    nums["t12_n_games"] = len(t12)
    nums["t12_lobby_auc_loco"] = round(roc_auc_score([1] * len(gen) + [0] * len(imp), gen + imp), 3)

    # --- T13: зміна заліза для P1 — тест на кожному місці, еталон з решти місць ---
    p1 = reg[reg["P"] == "P1"]
    rows = []
    for place in sorted(p1["place"].unique()):
        test = p1.loc[p1["place"] == place, "demo_id"]
        enroll = p1.loc[p1["place"] != place, "demo_id"]
        for d in test:
            r = {"гра": R.loc[d, "game"], "тест": place,
                 "еталон": " + ".join(sorted(p1.loc[p1["place"] != place, "place"].unique())),
                 "мапа": R.loc[d, "mapname"]}
            for ch in chans:
                s, me = lobby_scores(ch, d, enroll, "P1")
                r[f"місце_{ch}"] = int((s > s[me]).sum() + 1)
            rows.append(r)
    t13 = pd.DataFrame(rows)
    t13.to_csv(OUT / "tables" / "T13_probe_hardware.csv", index=False)
    for ch in chans:
        nums[f"t13_{ch}_mean_rank"] = round(float(t13[f"місце_{ch}"].mean()), 2)
        nums[f"t13_{ch}_top1"] = int((t13[f"місце_{ch}"] == 1).sum())
    nums["t13_n_tests"] = len(t13)

    # --- T14: сліпий тест (вердикти правила, зафіксованого до останніх ігор) ---
    bt = pd.read_csv(PROBE / "blind_test.csv")
    bt["demo_id"] = bt["demo"].map({d[:8]: d for d in R.index})
    t14 = pd.DataFrame({
        "гра": bt["demo_id"].map(R["game"]), "мапа": "de_" + bt["map"],
        "хто_грав": bt["demo_id"].map(R["P"]), "місце": bt["demo_id"].map(R["place"]),
        "оцінено_після_фіксації": bt["після фіксації"],
        "запас_lda": bt["LDA запас"].round(2),
        "вердикт": bt["вердикт"].map(VERDICT),
        "точна_перша_куля": bt["точна куля"].round(2)}).sort_values("гра")
    t14["вірно"] = np.where(t14["вердикт"] == "утримався", "утримався",
                            np.where(t14["вердикт"] == t14["хто_грав"], "так", "ні"))
    # Повторне обчислення моделлю, навченою лише на професійних гравцях (виправлення
    # 02.11.2026: під час сліпого тесту LDA-проєкція бачила 5 платформних ігор P1).
    # Стовпці сліпого тесту лишаються як протокол рішень; поруч — повторне обчислення.
    t14 = t14.rename(columns={"запас_lda": "запас (сліпий тест)", "вердикт": "рішення (сліпий тест)",
                              "вірно": "правильне (сліпий тест)"})
    cons = PROBE / f"consistency_{P2_SID}.csv"
    if cons.exists():
        c = pd.read_csv(cons)
        c["demo_id"] = c["demo"].map({d[:8]: d for d in R.index})
        sim = c.set_index(c["demo_id"].map(R["game"]))
        g = t14["гра"]
        t14["запас"] = g.map(sim["LDA запас"]).round(2)
        t14["схожість переможця"] = g.map(sim["LDA схожість переможця"]).round(2)
        t14["межа «свій»"] = g.map(sim["межа «свій»"]).round(2)
        t14["рішення"] = g.map(sim["вердикт"]).map(VERDICT)
        t14["правильне"] = np.where(t14["рішення"] == "утримався", "утримався",
                                    np.where(t14["рішення"] == t14["хто_грав"], "так", "ні"))
        nums |= {"t14r_correct": int((t14["правильне"] == "так").sum()),
                 "t14r_abstain": int((t14["правильне"] == "утримався").sum()),
                 "t14r_wrong": int((t14["правильне"] == "ні").sum()),
                 "t14r_owner_margin_min": float(t14.loc[t14["хто_грав"] == "P2", "запас"].min()),
                 "t14r_thr": float(t14["межа «свій»"].iloc[0])}
    t14 = t14[["гра", "мапа", "хто_грав", "місце", "оцінено_після_фіксації", "рішення (сліпий тест)",
               "запас", "схожість переможця", "межа «свій»", "рішення", "правильне", "точна_перша_куля",
               "запас (сліпий тест)", "правильне (сліпий тест)"]]
    t14.to_csv(OUT / "tables" / "T14_probe_blind.csv", index=False)
    own = t14["хто_грав"] == "P2"
    nums |= {"t14_n": len(t14), "t14_n_owner": int(own.sum()), "t14_n_other": int((~own).sum()),
             "t14_correct": int((t14["правильне (сліпий тест)"] == "так").sum()),
             "t14_abstain": int((t14["правильне (сліпий тест)"] == "утримався").sum()),
             "t14_wrong": int((t14["правильне (сліпий тест)"] == "ні").sum()),
             "t14_after_freeze": int(t14["оцінено_після_фіксації"].sum()),
             "t14_sign_ok": int(((t14["запас"] > 0) == own).sum()),
             "t14_owner_margin_min": float(t14.loc[own, "запас (сліпий тест)"].min()),
             "t14_acc_owner_min": float(t14.loc[own, "точна_перша_куля"].min()),
             "t14_acc_other_max": float(t14.loc[~own, "точна_перша_куля"].max())}

    # --- T15: точність першої кулі з гвинтівки ---
    S = pd.read_parquet(PROBE / "first_shots_technique.parquet")
    S = S[S["cls"] == "rifle"].copy()
    S["sid"] = S["steamid"].astype("int64")
    S = S[S["demo_id"].isin(R.index)]
    S = S[[slot[d] == s for d, s in zip(S["demo_id"], S["sid"])]]
    S["P"] = S["demo_id"].map(R["P"])
    S["place"] = S["demo_id"].map(R["place"])
    t15 = (S.groupby(["P", "place"]).agg(ігор=("demo_id", "nunique"), куль=("accurate", "size"),
                                          точна=("accurate", "mean"),
                                          повний_біг=("r", lambda r: (r > 0.75).mean()))
           .round(3).reset_index().rename(columns={"P": "учасник", "place": "місце"}))
    t15.to_csv(OUT / "tables" / "T15_probe_first_bullet.csv", index=False)
    for _, r in t15.iterrows():
        k = {"дім": "home", "клуб А": "clubA", "клуб Б": "clubB"}[r["місце"]]
        nums[f"t15_{r['учасник']}_{k}_acc"] = float(r["точна"])

    (OUT / "numbers_probe.json").write_text(json.dumps(nums, indent=2, ensure_ascii=False))
    for name, t in [("T12", t12), ("T13", t13), ("T14", t14), ("T15", t15)]:
        print(f"\n{name}:\n{t.to_string(index=False)}")
    print("\n", json.dumps(nums, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
