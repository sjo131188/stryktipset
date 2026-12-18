"""Finns det en edge på Stryktipset? Förväntat värde (EV) per rad mot folkets streck.

EV(rad) = sum över utfall o med 10–13 rätt:  P(o) * pott_k / (1 + andra vinnare_k(o))
- P(o): Svenska Spels startodds (finns före spelstopp, marginal borttagen).
- Andra vinnare: omsättning * P(folkrad har k rätt | o), kalibrerat mot faktiska vinnare.
- Pott: faktisk pott per nivå i omgången (belopp * vinnare).

Kräver data/svs/ och data/utdelning.csv från hamta_stryktipset.py.  Kör: python backtest.py
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA = Path(__file__).parent / "data"
TECKEN = "1X2"
NIVÅER = [13, 12, 11, 10]
KANDIDATER = 500  # rader per omgång att leta bästa EV bland
rng = np.random.default_rng(0)


def pb(p: np.ndarray) -> np.ndarray:
    """Poisson-binomial längs sista axeln: P(K=k), k=0..13, för oberoende träffsannolikheter p."""
    d = np.zeros(p.shape[:-1] + (14,))
    d[..., 0] = 1
    for i in range(p.shape[-1]):
        x = p[..., i, None]
        d[..., 1:] = d[..., 1:] * (1 - x) + d[..., :-1] * x
        d[..., 0] *= 1 - x[..., 0]
    return d


def ladda() -> list[dict]:
    u = pd.read_csv(DATA / "utdelning.csv").set_index("Omgång")
    omg = []
    for nr, r in u.iterrows():
        if "-" in r.rad:
            continue
        d = json.loads((DATA / "svs" / f"{nr}.json").read_text())
        ev = sorted(d["drawEvents"], key=lambda e: e["eventNumber"])
        if any(not (e.get("startOdds") or {}).get("one") for e in ev):
            continue  # startodds saknas före 2022
        inv = np.array([[1 / float(e["startOdds"][k].replace(",", ".")) for k in ["one", "x", "two"]] for e in ev])
        folk = np.array([[r[f"folk{t}_{i}"] for t in TECKEN] for i in range(1, 14)], float)
        pott = {k: r[f"u{k}"] * r[f"vinnare{k}"] for k in NIVÅER}
        omg.append({"nr": nr, "q": inv / inv.sum(1, keepdims=True), "f": folk / folk.sum(1, keepdims=True),
                    "rad": np.array([TECKEN.index(c) for c in r.rad]), "N": r.omsättning, "pott": pott,
                    "u": {k: r[f"u{k}"] for k in NIVÅER}, "vinnare": {k: r[f"vinnare{k}"] for k in NIVÅER}})
    return omg


def kalibrera(omg: list[dict]) -> dict:
    """log(faktiska vinnare) = a + b*log E + c*(log E)^2 per nivå, E = vinnare om folket spelade oberoende tecken.
    Kvadraten behövs: ovanliga rader delas av fler än en rak linje säger (folkets system sprider sig),
    med rak linje överskattades utdelningen för de mest ovanliga femtedelen med 6–25 %."""
    kal = {}
    for k in NIVÅER:
        E = np.array([o["N"] * pb(o["f"][np.arange(13), o["rad"]])[k] for o in omg])
        W = np.array([o["vinnare"][k] for o in omg])
        ok = W > 0
        x = np.log(E[ok])
        kal[k] = (*sm.OLS(np.log(W[ok]), np.c_[np.ones_like(x), x, x ** 2]).fit().params, x.min())
    return kal


# Alla utfall med 10–13 rätt relativt en rad, som förskjutning 0/1/2 per match
OFFS = np.array([[dict(zip(pos, sk)).get(i, 0) for i in range(13)]
                 for d in range(4) for pos in itertools.combinations(range(13), d)
                 for sk in itertools.product([1, 2], repeat=d)], np.int8)
K = 13 - (OFFS > 0).sum(1)


def ev(rader: np.ndarray, o: dict, kal: dict, pottandel: dict, bit: int = 50, per_nivå: bool = False) -> np.ndarray:
    """EV per rad (kr per 1 kr insats) för rader med form (n, 13). per_nivå: (n, 4) för 13/12/11/10 rätt
    plus (n, 4) med sannolikheten för varje nivå."""
    a, b, c, xmin = (np.array([kal[k][j] for k in K]) for j in range(4))
    pott = np.array([o["pott"][k] if o["vinnare"][k] > 0 else pottandel[k] * o["N"] for k in K])
    ut = []
    for i in range(0, len(rader), bit):
        utfall = (rader[i:i + bit, None, :] + OFFS) % 3            # (n, 2627, 13)
        P = o["q"][np.arange(13), utfall].prod(-1)
        andra = o["N"] * np.take_along_axis(pb(o["f"][np.arange(13), utfall]), K[None, :, None], -1)[..., 0]
        # shortcut: rader ovanligare än någon historisk rad får samma antal andra vinnare som den ovanligaste,
        # kurvan vänder annars uppåt; försiktigt (för lågt EV för de mest extrema raderna)
        x = np.maximum(np.log(np.maximum(andra, 1e-12)), xmin)
        andra = np.exp(a + b * x + c * x ** 2)
        v = P * pott / (1 + andra)
        ut.append(np.concatenate([np.stack([x[:, K == k].sum(1) for k in NIVÅER], 1) for x in (v, P)], 1)
                  if per_nivå else v.sum(1))
    return np.concatenate(ut)


def faktiskt(rad: np.ndarray, o: dict) -> float:
    k = int((rad == o["rad"]).sum())
    if k < 10:
        return 0.0
    w = o["vinnare"][k]
    return o["pott"][k] / (w + 1) if w else np.nan  # nan: ingen annan vann, potten okänd


def main() -> None:
    omg = ladda()
    kal = kalibrera(omg)
    pottandel = {k: (np.median if k == 13 else np.mean)([o["pott"][k] / o["N"] for o in omg if o["vinnare"][k]]) for k in NIVÅER}
    print(f"{len(omg)} omgångar med startodds. Återbetalning (pott/omsättning): {sum(pottandel.values()):.3f}\n")

    res = []
    for o in omg:
        folkrader = np.stack([rng.choice(3, KANDIDATER, p=o["f"][i]) for i in range(13)], 1)
        oddsrader = np.stack([rng.choice(3, KANDIDATER, p=o["q"][i]) for i in range(13)], 1)
        ev_folk = ev(folkrader, o, kal, pottandel)
        nivå = ev(oddsrader, o, kal, pottandel, per_nivå=True)
        ev_odds = nivå[:, :4].sum(1)
        toppi = np.argsort(ev_odds)[-100:]
        träff = (oddsrader[toppi] == o["rad"]).sum(1)
        favorit, populär = o["q"].argmax(1), o["f"].argmax(1)
        bäst = oddsrader[ev_odds.argmax()]
        topp = oddsrader[np.argsort(ev_odds)[-100:]]
        res.append({
            "nr": o["nr"], "pott_per_kr": sum(o["pott"].values()) / o["N"] if all(o["vinnare"].values()) else np.nan,
            "ev_kontroll": ev(folkrader[:200], dict(o, q=o["f"]), kal, pottandel).mean(), "jackpott": o["pott"][13] / o["N"] > 1.3 * pottandel[13],
            "ev_folkrad": ev_folk.mean(), "ev_oddsrad": ev_odds.mean(),
            "ev_favorit": ev(favorit[None], o, kal, pottandel)[0], "ev_populär": ev(populär[None], o, kal, pottandel)[0],
            "ev_bäst": ev_odds.max(), "ev_topp100": ev_odds[np.argsort(ev_odds)[-100:]].mean(),
            "fakt_favorit": faktiskt(favorit, o), "fakt_bäst": faktiskt(bäst, o),
            "fakt_topp100": np.nanmean([faktiskt(r, o) for r in topp]),
            "rätt_bäst": int((bäst == o["rad"]).sum()),
            **{f"ev{k}_modell": nivå[toppi, j].mean() for j, k in enumerate(NIVÅER)},
            **{f"P{k}_modell": nivå[toppi, 4 + j].mean() for j, k in enumerate(NIVÅER)},
            **{f"P{k}_fakt": (träff == k).mean() for k in NIVÅER},
            **{f"ev{k}_fakt": (träff == k).mean() * o["pott"][k] / (o["vinnare"][k] + 1) for k in NIVÅER},
        })
    r = pd.DataFrame(res)

    # Självkontroll: om folket hade rätt sannolikheter ska en folkrad få potten per omsatt krona
    k = r.dropna(subset=["pott_per_kr"])
    bias = k.ev_kontroll.mean() / k.pott_per_kr.mean()
    print(f"Modellkontroll: EV folkrad (folket som facit) / faktisk pott per kr = {bias:.3f}")
    assert 0.85 < bias < 1.15, bias

    kol = ["ev_folkrad", "ev_oddsrad", "ev_populär", "ev_favorit", "ev_topp100", "ev_bäst"]
    print("Förväntat värde per 1 kr (modell). >1 = edge:")
    print(r.groupby("jackpott")[kol].mean().rename(index={False: "vanlig", True: "jackpott"})
          .T.assign(alla=r[kol].mean()).round(3), "\n")
    print("Andel omgångar där bästa raden har EV > 1:", (r.ev_bäst > 1).mean().round(3))

    print("\nFaktisk utdelning per 1 kr (brusigt, 13 rätt avgör):")
    print(r[["fakt_favorit", "fakt_topp100", "fakt_bäst"]].mean().round(3).to_string())
    print("Bästa raden, antal rätt:", r.rätt_bäst.value_counts().sort_index().to_dict())

    print("\nTopp 100-raderna per vinstnivå: stämmer modellen där det går att kontrollera?")
    print(pd.DataFrame({k: {"P modell": r[f"P{k}_modell"].mean(), "P faktiskt": r[f"P{k}_fakt"].mean(),
                            "förväntade träffar": r[f"P{k}_modell"].sum() * 100, "faktiska träffar": r[f"P{k}_fakt"].sum() * 100,
                            "EV modell": r[f"ev{k}_modell"].mean(), "EV faktiskt": r[f"ev{k}_fakt"].mean()}
                        for k in NIVÅER}).T.round(5).to_string())
    r.to_csv(DATA / "backtest.csv", index=False)


if __name__ == "__main__":
    main()
