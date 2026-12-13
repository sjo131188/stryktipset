"""Faktormodell: vilka parametrar felbedömer folket, och spelar de någon roll?

En rad per tecken (1, X, 2) i varje kopplad Stryktipsmatch. Logistisk regression där folkets
streck är utgångspunkt (offset): varje koefficient säger hur mycket den faktorn flyttar den
verkliga chansen bort från folkets. Positiv = tecknet vinner oftare än folket tror (understreckat).
Kontinuerliga faktorer är standardiserade (per standardavvikelse), så storlekarna går att jämföra.

Kräver data/stryktipset_kopplad.csv (kör analys.py först).  Kör: python faktorer.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA = Path(__file__).parent / "data"
STORA = {"Man City", "Liverpool", "Arsenal", "Chelsea", "Man United", "Tottenham"}
GRÄNS = "2024-07-01"  # träna före, testa efter


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def tecken_data() -> pd.DataFrame:
    m = pd.read_csv(DATA / "stryktipset_kopplad.csv", low_memory=False).dropna(subset=["FTR", "formdiff"])
    utfall = m.FTR.map({"H": "1", "D": "X", "A": "2"})
    delar = []
    for t, p, lag, form_eget, form_mot, ms_eget, ms_mot in [
            ("1", "p1", "HomeTeam", "form1_p", "form2_p", "form1_ms", "form2_ms"),
            ("X", "pX", None, None, None, None, None),
            ("2", "p2", "AwayTeam", "form2_p", "form1_p", "form2_ms", "form1_ms")]:
        d = pd.DataFrame({
            "match": m.Omgång * 100 + m.Match, "datum": pd.to_datetime(m.Date), "tecken": t,
            "vann": (utfall == t).astype(int), "folk": m[f"folk{t}"] / 100, "odds": m[p],
            "kryss": int(t == "X"), "borta": int(t == "2"),
            "storklubb": m[lag].isin(STORA).astype(int) if lag else 0,
            "formskillnad": (m[form_eget] - m[form_mot]) if lag else 0.0,
            "målskillnad_form": (m[ms_eget] - m[ms_mot]) if lag else 0.0,
            "premier_league": (m.SvSLiga == "Premier League").astype(int),
            "säsongsstart": pd.to_datetime(m.Date).dt.month.isin([8, 9]).astype(int),
        })
        delar.append(d)
    L = pd.concat(delar, ignore_index=True)
    L["odds_mot_folk"] = logit(L.odds) - logit(L.folk)   # där oddsen och folket säger olika
    L["favorit"] = L.folk                                   # hur stort tecknet är streckat
    return L


FAKTORER = ["odds_mot_folk", "favorit", "kryss", "borta", "storklubb",
            "formskillnad", "målskillnad_form", "premier_league", "säsongsstart"]


def skatta(L: pd.DataFrame, faktorer: list[str], offset: str) -> sm.regression.linear_model.RegressionResults:
    X = L[faktorer].astype(float)
    kont = [f for f in faktorer if X[f].nunique() > 2]
    X[kont] = (X[kont] - X[kont].mean()) / X[kont].std()
    X = sm.add_constant(X)
    return sm.GLM(L.vann, X, family=sm.families.Binomial(), offset=logit(L[offset])) \
        .fit(cov_type="cluster", cov_kwds={"groups": L.match})  # tre tecken per match hänger ihop


def tabell(res) -> pd.DataFrame:
    t = pd.DataFrame({"koef": res.params, "p-värde": res.pvalues}).drop("const")
    t["spelar roll"] = np.where(t["p-värde"] < 0.01, "***", np.where(t["p-värde"] < 0.05, "*", ""))
    return t.reindex(t.koef.abs().sort_values(ascending=False).index).round(3)


def logloss(L: pd.DataFrame, p: pd.Series) -> float:
    p = p / p.groupby(L.match).transform("sum")  # 1+X+2 = 100 %
    return -np.log(p[L.vann == 1]).sum() / L.match.nunique()


def main() -> None:
    L = tecken_data()
    print(f"{L.match.nunique()} matcher, {len(L)} tecken\n")

    utan_odds = [f for f in FAKTORER if f != "odds_mot_folk"]
    a0 = skatta(L, utan_odds, "folk")
    print("1. Vilka egenskaper beskriver folkets fel? (offset = folkets streck, utan odds)")
    print("   + = tecknet vinner oftare än folket tror (understreckat), - = överstreckat")
    print(tabell(a0), "\n")

    a = skatta(L, FAKTORER, "folk")
    sd = L.odds_mot_folk.std()
    print("2. Samma modell med oddsen som faktor: finns något kvar som oddsen inte redan förklarar?")
    print(tabell(a))
    print(f"   odds_mot_folk per enhet log-odds: {a.params['odds_mot_folk'] / sd:.2f} "
          "(1 = lita helt på oddsen, 0 = lita helt på folket)\n")

    # Out-of-sample: skatta på äldre säsonger, testa på senare
    tr, te = L[L.datum < GRÄNS], L[L.datum >= GRÄNS].copy()
    for namn, fakt in [("modell utan odds", utan_odds), ("modell med odds", FAKTORER)]:
        res = skatta(tr, fakt, "folk")
        X = te[fakt].astype(float)
        kont = [f for f in fakt if tr[f].nunique() > 2]
        X[kont] = (X[kont] - tr[kont].mean()) / tr[kont].std()
        te[namn] = res.predict(sm.add_constant(X, has_constant="add"), offset=logit(te.folk))
    print(f"Out-of-sample (tränad före {GRÄNS}, testad på {te.match.nunique()} senare matcher), log-loss per match "
          "(lägre = bättre):")
    print(pd.Series({k: logloss(te, te[k]) for k in ["folk", "modell utan odds", "odds", "modell med odds"]}).round(4).to_string())


if __name__ == "__main__":
    main()
