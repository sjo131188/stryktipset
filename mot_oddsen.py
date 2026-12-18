"""Vilka faktorer underskattar oddsen? Utfall per tecken ~ offset logit(oddsens sannolikhet) + faktorer.

Skattas på t.o.m. 23/24 och testas på 24/25-. Kräver data/matcher_med_variabler.csv (analys.py).
Kör: python mot_oddsen.py        (fredagsodds som utgångspunkt)
     python mot_oddsen.py AvgC   (stängningsodds)
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm

import egen_modell as em

BAS = sys.argv[1] if len(sys.argv) > 1 else "Avg"  # Avg = fredag, AvgC = stängning
a = em.läs()
k = (a.FTHG.sum() + a.FTAG.sum()) / (a.HST.sum() + a.AST.sum())

# Rullande lagvärden från tidigare matcher (5 senaste): tur = mål minus förväntat från skott på mål, skott på mål-skillnad
lång = pd.concat([
    pd.DataFrame({"i": a.index, "lag": a.HomeTeam, "h": 1, "tur": a.FTHG - k * a.HST,
                  "sot": a.HST - a.AST, "rött": a.HR}),
    pd.DataFrame({"i": a.index, "lag": a.AwayTeam, "h": 0, "tur": a.FTAG - k * a.AST,
                  "sot": a.AST - a.HST, "rött": a.AR})]).sort_values("i")
g = lång.groupby("lag")
for c in ["tur", "sot"]:
    lång[c + "_f"] = g[c].transform(lambda s: s.shift().rolling(5, min_periods=3).mean())
lång["rött_f"] = g["rött"].shift()
lång = lång.fillna(0)
for h, s in [(1, "1"), (0, "2")]:
    d = lång[lång.h == h].set_index("i")
    for c in ["tur_f", "sot_f", "rött_f"]:
        a[c + s] = d[c].reindex(a.index).values

inv = 1 / a[[f"{BAS}H", f"{BAS}D", f"{BAS}A"]].values
p = inv / inv.sum(1, keepdims=True)
y = np.select([a.FTHG > a.FTAG, a.FTHG == a.FTAG], [0, 1], 2)

rader = []
for t, (s, o) in enumerate([("1", "2"), (None, None), ("2", "1")]):
    r = pd.DataFrame({"match": a.index, "test": a.Säsong > em.VALIDERING, "p": p[:, t], "vann": (y == t).astype(int),
                      "kryss": int(t == 1), "liga_låg_kryss": int(t == 1) * a.Liga.isin(["E2", "E3"]).astype(int)})
    def diff(c):
        return 0 if s is None else a[c + s] - a[c + o]
    r["favoritgrad"] = np.log(p[:, t] / (1 - p[:, t]))  # utöver offset: favorit/skräll-snedvridning
    r["form"] = diff("form")
    r["tur i form"] = diff("tur_f")
    r["skott på mål-form"] = diff("sot_f")
    r["rött förra matchen"] = diff("rött_f")
    r["uppflyttad"] = diff("upp")
    r["nedflyttad"] = diff("ned")
    rader.append(r)
L = pd.concat(rader, ignore_index=True)
F = ["favoritgrad", "kryss", "liga_låg_kryss", "form", "tur i form", "skott på mål-form", "rött förra matchen",
     "uppflyttad", "nedflyttad"]

tr, te = L[~L.test], L[L.test]
off = lambda d: np.log(d.p / (1 - d.p))
res = sm.GLM(tr.vann, sm.add_constant(tr[F]), family=sm.families.Binomial(), offset=off(tr)) \
    .fit(cov_type="cluster", cov_kwds={"groups": tr.match})
print(f"Utgångspunkt: {'fredagsodds' if BAS == 'Avg' else 'stängningsodds'}. Skattat på t.o.m. 23/24 ({tr.match.nunique()} matcher).")
print("Koefficient > 0: oddsen underskattar tecknet när faktorn är hög.\n")
print(pd.DataFrame({"koef": res.params, "±2SE": 2 * res.bse, "p": res.pvalues}).round(3).to_string())

# Test 24/25-: blir sannolikheterna bättre? Normera tre tecken till summa 1.
q = res.predict(sm.add_constant(te[F], has_constant="add"), offset=off(te)).values.reshape(3, -1).T
q = q / q.sum(1, keepdims=True)
pt = te.p.values.reshape(3, -1).T
yt = te.vann.values.reshape(3, -1).T.argmax(1)
d = -np.log(q[np.arange(len(yt)), yt]) + np.log(pt[np.arange(len(yt)), yt])
print(f"\nTest 24/25– ({len(yt)} matcher): log-loss oddsen {-np.log(pt[np.arange(len(yt)), yt]).mean():.4f}, "
      f"med faktorer {(-np.log(q[np.arange(len(yt)), yt])).mean():.4f}, skillnad {d.mean():+.4f} ± {2 * d.std() / np.sqrt(len(d)):.4f}")
