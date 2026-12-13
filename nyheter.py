"""Påverkar veckans nyheter (skador, avstängningar, startelvor) utfallet, och hänger folket med?

Nyhetsdata med tidsstämplar finns inte gratis historiskt, så oddsrörelsen används som mått:
marknaden flyttar oddsen när nyheter kommer. Tre tidpunkter:
  start      Svenska Spels startodds när omgången öppnar (mån/tis)
  fredag     football-datas snittodds (fredag eftermiddag)
  stängning  football-datas snittodds vid avspark (efter startelvorna)
Folkets streck är från spelstopp (lördag 15:59).

Kräver data/stryktipset_kopplad.csv (analys.py) och data/svs/ (hamta_stryktipset.py).  Kör: python nyheter.py
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA = Path(__file__).parent / "data"


def startodds(omg: int, match: int, cache: dict = {}) -> list[float]:
    """Startodds 1/X/2 och 1 om startelvan (~1 h före avspark) var känd vid spelstopp, annars 0."""
    if omg not in cache:
        d = json.loads((DATA / "svs" / f"{omg}.json").read_text())
        stopp = datetime.fromisoformat(d["regCloseTime"])
        cache[omg] = {e["eventNumber"]: (e.get("startOdds") or {},
                      datetime.fromisoformat(e["match"]["matchStart"]) <= stopp + timedelta(hours=1))
                      for e in d["drawEvents"]}
    s, elva = cache[omg].get(match, ({}, False))
    return [float(s[k].replace(",", ".")) if s.get(k) else np.nan for k in ["one", "x", "two"]] + [float(elva)]


def main() -> None:
    m = pd.read_csv(DATA / "stryktipset_kopplad.csv", low_memory=False).dropna(subset=["FTR"])
    m[["s1", "sX", "s2", "elva_före_stopp"]] = np.array([startodds(o, k) for o, k in zip(m.Omgång, m.Match)])
    m = m.dropna(subset=["s1", "AvgCH"]).reset_index(drop=True)

    def norm(kol):
        inv = 1 / m[kol]
        return inv.div(inv.sum(1), axis=0).values

    P = {"start (mån/tis)": norm(["s1", "sX", "s2"]), "fredag": m[["p1", "pX", "p2"]].values,
         "stängning (avspark)": norm(["AvgCH", "AvgCD", "AvgCA"]),
         "folket (lör 15:59)": m[["folk1", "folkX", "folk2"]].values / 100}
    Y = np.stack([(m.FTR == c).values for c in "HDA"], 1)

    print(f"{len(m)} matcher. Blir sannolikheterna bättre under veckan? (lägre = bättre)")
    for n, p in P.items():
        print(f"  {n:22} log-loss {-np.log(p[Y]).mean():.4f}")

    start, stäng, folk = P["start (mån/tis)"].ravel(), P["stängning (avspark)"].ravel(), P["folket (lör 15:59)"].ravel()
    rörelse, y = stäng - start, Y.ravel().astype(float)
    grupper = np.repeat(np.arange(len(m)), 3)  # tre tecken per match hänger ihop

    följer = sm.OLS(folk - start, sm.add_constant(rörelse)).fit()
    rest = sm.OLS(y - folk, sm.add_constant(rörelse)).fit(cov_type="cluster", cov_kwds={"groups": grupper})
    print(f"\nOddsrörelse start -> stängning: SD {rörelse.std():.3f}, {np.mean(abs(rörelse) > .05):.1%} av tecknen > 5 pe")
    print(f"Folket följer rörelsen till {följer.params[1]:.0%} (100 % = tar in nyheterna fullt ut)")
    print(f"Utfall minus folket per enhet rörelse: {rest.params[1]:.2f} (p = {rest.pvalues[1]:.3f}); "
          "> 0 = folket reagerar för lite")

    tidig, sen = (P["fredag"] - P["start (mån/tis)"]).ravel(), (stäng - P["fredag"].ravel())
    fas = sm.OLS(folk - start, sm.add_constant(np.column_stack([tidig, sen]))).fit()
    mom = sm.OLS(sen, sm.add_constant(tidig)).fit(cov_type="cluster", cov_kwds={"groups": grupper})
    print(f"Folket följer tidiga nyheter (mån -> fre) till {fas.params[1]:.0%}, "
          f"sena (fre -> avspark, t.ex. startelvor) till {fas.params[2]:.0%}")
    elva = np.repeat(m.elva_före_stopp.values, 3) == 1
    for namn, i in [("startelvan känd före spelstopp", elva), ("startelvan efter spelstopp", ~elva)]:
        f = sm.OLS((folk - start)[i], sm.add_constant(np.column_stack([tidig[i], sen[i]]))).fit()
        r = sm.OLS((y - folk)[i], sm.add_constant(sen[i])).fit(cov_type="cluster", cov_kwds={"groups": grupper[i]})
        print(f"  {namn:32} {i.sum() // 3:>5} matcher: folket följer sen rörelse {f.params[2]:.0%}, "
              f"utfall minus folket per sen rörelse {r.params[1]:.2f} (p = {r.pvalues[1]:.3f})")
    print(f"Momentum: {mom.params[1]:.0%} av den tidiga rörelsen fortsätter efter fredag (p = {mom.pvalues[1]:.3f})")

    print("\nPer säsong (log-loss, lägre = bättre; nyhetsvinst = start minus stängning):")
    rader = []
    for s, i in m.groupby("Säsong").indices.items():
        ll = {n: -np.log(p[i][Y[i]]).mean() for n, p in P.items()}
        r = (P["stängning (avspark)"][i] - P["start (mån/tis)"][i]).ravel()
        f = sm.OLS((P["folket (lör 15:59)"][i] - P["start (mån/tis)"][i]).ravel(), sm.add_constant(r)).fit()
        rader.append({"säsong": int(s), "matcher": len(i), "start": ll["start (mån/tis)"],
                      "stängning": ll["stängning (avspark)"], "folk": ll["folket (lör 15:59)"],
                      "nyhetsvinst": ll["start (mån/tis)"] - ll["stängning (avspark)"], "folket följer": f.params[1]})
    print(pd.DataFrame(rader).round(4).to_string(index=False))

    L = pd.DataFrame({"rörelse": rörelse, "start": start, "stängning": stäng, "folk": folk, "faktiskt": y})
    print("\nPer oddsrörelse (- = laget/tecknet blev sämre under veckan, + = bättre):")
    print(L.groupby(pd.cut(L.rörelse, [-1, -.08, -.04, -.015, .015, .04, .08, 1]), observed=True)
          .agg(n=("faktiskt", "size"), start=("start", "mean"), stängning=("stängning", "mean"),
               folk=("folk", "mean"), faktiskt=("faktiskt", "mean")).round(3))


if __name__ == "__main__":
    main()
