"""Föreslår värderader för nästa Stryktipsomgång och hur mycket som är rimligt att satsa.

Samma modell som backtest.py: startodds som sannolikhet, folkets streck för hur många andra
som har samma rad, kalibrerad mot historiska vinnare. Folkets streck ändras fram till spelstopp:
kör så nära spelstopp som möjligt (lördag ~15:30).

Kör:  python nasta_rad.py                      (nästa öppna omgång, 100 kr, bankrulle 10 000 kr)
      python nasta_rad.py --budget 200 --bankrulle 20000
      python nasta_rad.py --omgang 4983          (testa på en gammal omgång)
      python nasta_rad.py --jackpot 26           (utlovad jackpott i Mkr = hela potten för 13 rätt)
      python nasta_rad.py --jackpot 26 --mellan  (sannolikare rader: oftare 13 rätt, mindre utdelning)
      python nasta_rad.py --jackpot 26 --mellan 50  (hälften sådana, hälften med högst värde)
"""
import argparse
import itertools

import numpy as np
import pandas as pd

import backtest as bt
from hamta_stryktipset import omgång

KANDIDATER = 500  # samma som backtest.py; fler kandidater väljer fram modellens fel
# shortcut: --mellan söker bland fler rader än som testats mot historiken (EV troligen för högt), kör utvardering först om det ska användas länge
SÖKDJUP = 60_000


def öppen_omgång(start: int) -> dict:
    for nr in range(start, start + 10):
        d = omgång(nr)
        if d and d.get("drawState") != "Finalized" and d.get("drawEvents"):
            return d
    raise SystemExit("Ingen öppen omgång hittades. Nästa brukar öppna i början av veckan.")


def kelly(ev_nivå: np.ndarray, p_nivå: np.ndarray) -> float:
    """Kellyandel av bankrullen per rad. Liten-insats-approximation: E[X-1] / E[(X-1)^2]."""
    b = np.divide(ev_nivå, p_nivå, out=np.zeros_like(ev_nivå), where=p_nivå > 0)  # utdelning per träff
    ex = (p_nivå * b).sum()
    ex2 = (p_nivå * (b - 1) ** 2).sum() + (1 - p_nivå.sum())  # förlust: X=0 -> (0-1)^2
    return max(0.0, (ex - 1) / ex2)


def jackpott_omsättning(tidigare: pd.DataFrame, jackpott: float) -> float:
    """Omsättningen i tidigare omgångar med (närmast) samma jackpott. Jackpottar lockar fler spelare."""
    pool = tidigare.u13 * tidigare.vinnare13
    jämn = (pool / 1e6).round() * 1e6
    garanti = tidigare[(pool > 0) & ((pool - jämn).abs() < 1000)]  # utlovade belopp ger jämna miljoner
    avstånd = (jämn[garanti.index] - jackpott).abs()
    return garanti[avstånd == avstånd.min()].omsättning.tail(6).median()


def försiktigt_ev(nivå: np.ndarray) -> np.ndarray:
    # utvardering.py (framåt utan läckage): 10–11 rätt stämmer inom ~10 %; 12 och 13 rätt träffas för sällan
    # för att kontrolleras (2 resp. ~0 väntade träffar på 200 omgångar) -> halvera dem
    return nivå[:, 2:4].sum(1) + nivå[:, 0:2].sum(1) * 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=100, help="kr att spela för, 1 kr per rad")
    ap.add_argument("--bankrulle", type=float, default=10_000, help="pengar du har avsatt för spel totalt")
    ap.add_argument("--omgang", type=int, help="omgångsnummer (standard: nästa öppna)")
    ap.add_argument("--jackpot", type=float, help="utlovad jackpott i miljoner kr, t.ex. 26")
    ap.add_argument("--mellan", type=int, nargs="?", const=100, default=0, metavar="PROCENT",
                    help="andel av raderna som är de sannolikaste med försiktigt EV minst 1 (utan värde: 100)")
    a = ap.parse_args()
    if a.jackpot is not None and not 1 <= a.jackpot <= 200:
        ap.error("--jackpot anges i miljoner kr, mellan 1 och 200")
    if not 0 <= a.mellan <= 100:
        ap.error("--mellan anges i procent, 0 till 100")

    historik = bt.ladda()
    kal = bt.kalibrera(historik)
    andel = {k: (np.median if k == 13 else np.mean)([o["pott"][k] / o["N"] for o in historik if o["vinnare"][k]]) for k in bt.NIVÅER}
    u = pd.read_csv(bt.DATA / "utdelning.csv")

    d = omgång(a.omgang) if a.omgang else öppen_omgång(int(u.Omgång.max()) + 1)
    ev = sorted(d["drawEvents"], key=lambda e: e["eventNumber"])
    # Senaste odds tar in veckans nyheter (skador m.m., se nyheter.py); startodds som reserv
    källa = [e if (e.get("odds") or {}).get("one") else None for e in ev]
    if any(not (e.get("odds") or e.get("startOdds") or {}).get("one") or not e.get("svenskaFolket") for e in ev):
        raise SystemExit("Odds eller folkets streck saknas ännu för någon match.")
    inv = np.array([[1 / float((e.get("odds") if k else e["startOdds"])[t].replace(",", ".")) for t in ["one", "x", "two"]]
                    for e, k in zip(ev, källa)])
    folk = np.array([[float(e["svenskaFolket"][k]) for k in ["one", "x", "two"]] for e in ev])

    tidigare = u[u.Omgång < d["drawNumber"]].tail(4)
    N = tidigare.omsättning.median()  # shortcut: omsättningen gissas från senaste veckorna
    pott = {k: andel[k] * N for k in bt.NIVÅER}
    if tidigare.vinnare13.iloc[-1] == 0:  # ingen 13-rättare förra veckan -> potten rullar över
        pott[13] += andel[13] * tidigare.omsättning.iloc[-1]
    if a.jackpot:  # ersätter rullpotten; API:t anger inte jackpotten
        J = a.jackpot * 1e6
        N = jackpott_omsättning(u[u.Omgång < d["drawNumber"]], J)
        pott = {k: andel[k] * N for k in bt.NIVÅER}
        pott[13] = max(J, pott[13])
    o = {"q": inv / inv.sum(1, keepdims=True), "f": folk / folk.sum(1, keepdims=True), "N": N,
         "pott": pott, "vinnare": {k: 1 for k in bt.NIVÅER}}

    def räkna(rader):
        return np.concatenate([bt.ev(rader[i:i + 5000], o, kal, andel, per_nivå=True) for i in range(0, len(rader), 5000)])

    val, n_val = np.empty((0, 13), int), np.empty((0, 8))
    n_mellan = round(a.budget * a.mellan / 100)
    if n_mellan:
        alla = np.array(list(itertools.product(range(3), repeat=13)))
        rader = alla[np.argsort(-o["q"][np.arange(13), alla].prod(1), kind="stable")[:SÖKDJUP]]  # sannolikast först
        nivå = räkna(rader)
        topp = np.flatnonzero(försiktigt_ev(nivå) >= 1)[:n_mellan]
        assert (försiktigt_ev(nivå[topp]) >= 1).all()
        if len(topp) < n_mellan and a.mellan == 100 and not len(topp):
            raise SystemExit("Ingen rad har försiktigt EV minst 1 i den här omgången. Kör utan --mellan, eller avstå.")
        val, n_val = rader[topp], nivå[topp]
    if a.mellan < 100:  # resten: högst EV bland slumpade kandidater, utan dubbletter
        rader = np.unique(np.stack([bt.rng.choice(3, KANDIDATER, p=o["q"][i]) for i in range(13)], 1), axis=0)
        rader = rader[~(rader[:, None, :] == val[None, :, :]).all(-1).any(1)]
        nivå = räkna(rader)
        topp = np.argsort(nivå[:, :4].sum(1))[::-1][:a.budget - len(val)]
        val, n_val = np.concatenate([val, rader[topp]]), np.concatenate([n_val, nivå[topp]])
    ev_val, försiktig = n_val[:, :4].sum(1), försiktigt_ev(n_val)
    assert len(np.unique(val, axis=0)) == len(val)

    n_senaste = sum(k is not None for k in källa)
    print(f"Odds: senaste för {n_senaste} av 13 matcher" + (", startodds för resten." if n_senaste < 13 else "."))
    print(f"Omgång {d['drawNumber']}, spelstopp {d['regCloseTime'][:16]}. "
          f"Pott 13 rätt ≈ {pott[13] / 1e6:.1f} Mkr{' (jackpott)' if pott[13] > 1.2 * andel[13] * N else ''}, "
          f"antagen omsättning {N / 1e6:.0f} Mkr\n")
    print(f"{'Match':<28}{'odds 1/X/2':>16}{'folk 1/X/2':>14}   dina rader 1/X/2")
    for i, e in enumerate(ev):
        andel_rader = [(val[:, i] == t).sum() for t in range(3)]
        print(f"{i + 1:>2} {e['eventDescription']:<25}{' '.join(f'{x:>4.0%}' for x in o['q'][i]):>16}"
              f"{' '.join(f'{x:>3.0f}' for x in folk[i]):>14}   {' '.join(f'{x:>3}' for x in andel_rader)}")

    print(f"\n{len(val)} rader à 1 kr. Förväntat värde per krona: modell {ev_val.mean():.2f}, "
          f"försiktigt {försiktig.mean():.2f} (vanlig folkrad ≈ 0,6).")
    # Summa över raderna = förväntat antal rader med träff (inte en sannolikhet; kan bli > 1)
    e13, e10 = n_val[:, 4].sum(), n_val[:, 4:].sum()
    print(f"Varav 13 rätt: {n_val[:, 0].mean():.2f} kr. Förväntat antal rader med 13 rätt: {e13:.4f} "
          f"(ungefär en 13-rättare per {1 / e13:,.0f} omgångar), med minst 10 rätt: {e10:.1f}")

    f_rad = kelly(n_val[:, :4].mean(0) * försiktig.mean() / ev_val.mean(), n_val[:, 4:].mean(0))
    f_paket = f_rad * len(val) / 4  # kvarts-Kelly: modellen är osäker
    print(f"\nInsats enligt kvarts-Kelly (försiktigt EV, bankrulle {a.bankrulle:,.0f} kr): "
          f"{f_paket * a.bankrulle:.4f} kr per omgång.")
    if f_paket > 0:
        print(f"För att Kelly ska motivera {len(val)} kr behövs en bankrulle på {len(val) / f_paket:,.0f} kr.")
    if försiktig.mean() < 1:
        print("Försiktigt EV < 1: ingen matematisk edge. Spela bara för nöjes skull, med pengar du kan förlora.")

    # Svenska Spels format för egna rader: rubrikrad, sedan en enkelrad per rad (E + tecken för match 1–13)
    fil = bt.DATA / "nasta_rader.txt"
    fil.write_text("Stryktipset\n" + "\n".join("E," + ",".join(bt.TECKEN[t] for t in r) for r in val) + "\n")
    print(f"Rader sparade i {fil.relative_to(bt.DATA.parent)} (Svenska Spels format för egna rader, ladda upp under Stryktipset).")


if __name__ == "__main__":
    main()
