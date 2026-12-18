"""Vad skulle strategin faktiskt ha gett? Gå framåt omgång för omgång utan framtidsläckage.

Varje omgång: kalibrera antalet andra vinnare på tidigare omgångar, välj de 100 rader med högst EV bland
500 kandidater (som nasta_rad.py), och räkna vad raderna faktiskt hade betalat enligt utdelningen.
Varianter: rak eller böjd kalibrering (backtest.kalibrera), och oddsen dragna mot folkets streck
(lambda) innan raderna rangordnas, mot att modellen väljer rader där oddsen råkar ha fel.

Kräver data/svs/ och data/utdelning.csv.  Kör: python utvardering.py  (~10 min; --rapport skriver ut igen från data/utvardering.csv)
"""
import numpy as np
import pandas as pd

import backtest as bt

START = 60           # första omgångarna används bara för kalibrering
RADER = 100
LAMBDA = [0.0, 0.25, 0.5]
rng = np.random.default_rng(1)


def kalibreringar(tidigare: list[dict]) -> dict:
    böjd = bt.kalibrera(tidigare)
    rak = {}
    for k in bt.NIVÅER:  # som före: log W = a + b log E
        E = np.array([o["N"] * bt.pb(o["f"][np.arange(13), o["rad"]])[k] for o in tidigare])
        W = np.array([o["vinnare"][k] for o in tidigare])
        ok = W > 0
        b, a = np.polyfit(np.log(E[ok]), np.log(W[ok]), 1)
        rak[k] = (a, b, 0.0, -np.inf)
    return {"rak": rak, "böjd": böjd}


def andra_vinnare(raw: np.ndarray, kal: dict) -> np.ndarray:
    a, b, c, xmin = (np.array([kal[k][j] for k in bt.K]) for j in range(4))
    x = np.maximum(np.log(np.maximum(raw, 1e-12)), xmin)
    return np.exp(a + b * x + c * x ** 2)


def utfall(rader: np.ndarray, o: dict, pottandel: dict) -> np.ndarray:
    """Faktisk utdelning per rad (kr). Våra egna vinnande rader delar potten med varandra."""
    k = (rader == o["rad"]).sum(1)
    ut = np.zeros(len(rader))
    for n in bt.NIVÅER:
        vår = k == n
        if not vår.any():
            continue
        W = o["vinnare"][n]
        pott = o["pott"][n] if W else pottandel[n] * o["N"]  # ingen annan vann: potten (inkl. ev. överföring) okänd
        if W and o["u"][n] == 0:
            pott = 0  # nivån betalades inte ut (för låg utdelning per vinnare)
        ut[vår] = pott / (W + vår.sum())
    return ut


def main() -> None:
    omg = sorted(bt.ladda(), key=lambda o: o["nr"])
    res = []
    for i in range(START, len(omg)):
        o, tidigare = omg[i], omg[:i]
        kal = kalibreringar(tidigare)
        # 10–12: medel (nivån betalas ibland inte ut alls); 13: median, överföring vid jackpott läggs på separat
        pottandel = {k: (np.median if k == 13 else np.mean)([t["pott"][k] / t["N"] for t in tidigare if t["vinnare"][k]]) for k in bt.NIVÅER}
        pott = np.array([pottandel[k] * o["N"] for k in bt.K])  # förväntad pott, som i nasta_rad
        kand = np.unique(np.stack([rng.choice(3, bt.KANDIDATER, p=o["q"][j]) for j in range(13)], 1), axis=0)
        folkrader = np.stack([rng.choice(3, RADER, p=o["f"][j]) for j in range(13)], 1)

        raw, P = [], {lam: [] for lam in LAMBDA}
        for s in range(0, len(kand), 50):
            u = (kand[s:s + 50, None, :] + bt.OFFS) % 3
            raw.append(o["N"] * np.take_along_axis(bt.pb(o["f"][np.arange(13), u]), bt.K[None, :, None], -1)[..., 0])
            for lam in LAMBDA:
                q = o["q"] ** (1 - lam) * o["f"] ** lam
                q /= q.sum(1, keepdims=True)
                P[lam].append(q[np.arange(13), u].prod(-1))
        raw = np.concatenate(raw)
        P = {lam: np.concatenate(v) for lam, v in P.items()}
        rad = {"nr": o["nr"], "folkrad": utfall(folkrader, o, pottandel).mean()}
        for kn, kv in kal.items():
            andel = pott / (1 + andra_vinnare(raw, kv))
            for lam in LAMBDA:
                v = P[lam] * andel
                topp = np.argsort(v.sum(1))[-RADER:]
                fakt = utfall(kand[topp], o, pottandel)
                träff = (kand[topp] == o["rad"]).sum(1)
                namn = f"{kn} λ{lam}"
                rad[f"{namn} EV"] = v[topp].sum(1).mean()
                rad[f"{namn} EV 10-12"] = v[topp][:, bt.K < 13].sum(1).mean()
                rad[f"{namn} faktiskt"] = fakt.mean()
                rad[f"{namn} faktiskt 10-12"] = fakt[träff < 13].sum() / RADER
                rad[f"{namn} 13 rätt"] = (träff == 13).sum()
                for n in (10, 11, 12):  # dela upp felet: träffsannolikhet och utdelning per träff
                    rad[f"{namn} P{n}"] = P[lam][topp][:, bt.K == n].sum()
                    rad[f"{namn} träff{n}"] = (träff == n).sum()
                    rad[f"{namn} EV{n}"] = v[topp][:, bt.K == n].sum()
                    rad[f"{namn} kr{n}"] = fakt[träff == n].sum()
        res.append(rad)
        if i % 20 == 0:
            print(f"  omgång {i + 1}/{len(omg)}", flush=True)
    r = pd.DataFrame(res)
    r.to_csv(bt.DATA / "utvardering.csv", index=False)
    rapport(r)


def rapport(r: pd.DataFrame) -> None:

    def ci(s):  # bootstrap över omgångar: raderna inom en omgång hänger ihop
        b = [rng.choice(s.values, len(s)).mean() for _ in range(2000)]
        return f"{s.mean():.3f} [{np.percentile(b, 5):.3f}–{np.percentile(b, 95):.3f}]"

    print(f"\n{len(r)} omgångar ({r.nr.min()}–{r.nr.max()}), {RADER} rader à 1 kr per omgång. Kr tillbaka per insatt krona.")
    print(f"Kontroll: slumpade folkrader {ci(r.folkrad)} (ska bli ungefär potten för 10–12 rätt, ~0,29: "
          "13 rätt träffas nästan aldrig med 100 rader)\n")
    print(f"{'variant':<14}{'modell EV':>10}{'modell 10-12':>14}{'faktiskt 10-12 [90 %]':>26}{'faktiskt allt [90 %]':>26}{'13 rätt':>9}")
    for kn in ["rak", "böjd"]:
        for lam in LAMBDA:
            n = f"{kn} λ{lam}"
            print(f"{n:<14}{r[n + ' EV'].mean():>10.3f}{r[n + ' EV 10-12'].mean():>14.3f}"
                  f"{ci(r[n + ' faktiskt 10-12']):>26}{ci(r[n + ' faktiskt']):>26}{int(r[n + ' 13 rätt'].sum()):>9}")
    h = len(r) // 2
    print("\nFaktiskt 10–12 rätt delat på modellens 10–12, första och andra halvan (1 = modellen stämmer):")
    for kn in ["rak", "böjd"]:
        for lam in LAMBDA:
            n = f"{kn} λ{lam}"
            print(f"  {n:<14}" + "  ".join(f"{r[n + ' faktiskt 10-12'][d].sum() / r[n + ' EV 10-12'][d].sum():.2f}"
                                            for d in (slice(0, h), slice(h, None))))
    uppdelning(r)


def uppdelning(r: pd.DataFrame) -> None:
    print("\nVar sitter felet? Modell mot faktiskt per nivå (summa över omgångar):")
    for n in [c[:-4] for c in r.columns if c.endswith(" P10")]:
        print(f"  {n:<12}" + "   ".join(
            f"{k} rätt: träffar {r[f'{n} P{k}'].sum():.0f}/{r[f'{n} träff{k}'].sum()}, "
            f"kr per träff {r[f'{n} EV{k}'].sum() / r[f'{n} P{k}'].sum():.0f}/{r[f'{n} kr{k}'].sum() / max(r[f'{n} träff{k}'].sum(), 1):.0f}"
            for k in (12, 11, 10)))


if __name__ == "__main__":
    import sys
    rapport(pd.read_csv(bt.DATA / "utvardering.csv")) if "--rapport" in sys.argv else main()

