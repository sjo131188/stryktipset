"""Faktormodell: vilka parametrar felbedömer folket, och spelar de någon roll?

En rad per tecken (1, X, 2) i varje kopplad Stryktipsmatch. Logistisk regression där folkets
streck är utgångspunkt (offset): varje koefficient säger hur mycket den faktorn flyttar den
verkliga chansen bort från folkets. Positiv = tecknet vinner oftare än folket tror (understreckat).
Kontinuerliga faktorer är standardiserade (per standardavvikelse), så storlekarna går att jämföra.

Kräver data/stryktipset_kopplad.csv (kör analys.py först).  Kör: python faktorer.py
"""
import json
from datetime import datetime, timedelta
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


def omgångsinfo(m: pd.DataFrame) -> pd.DataFrame:
    """Tidningstips, startelva före spelstopp, jackpott och omsättning från Svenska Spels data."""
    u = pd.read_csv(DATA / "utdelning.csv").set_index("Omgång")
    jackpott = (u.vinnare13.shift(1) == 0).astype(int)  # ingen 13-rättare förra omgången -> potten rullar över
    rader, cache = [], {}
    for omg, nr in zip(m.Omgång, m.Match):
        if omg not in cache:
            d = json.loads((DATA / "svs" / f"{omg}.json").read_text())
            cache[omg] = (datetime.fromisoformat(d["regCloseTime"]), {e["eventNumber"]: e for e in d["drawEvents"]})
        stopp, ev = cache[omg]
        e = ev[nr]
        tt = e.get("tioTidningarsTips") or {}
        rader.append({
            **{f"tidn{t}": tt.get(k, np.nan) / 10 for t, k in [("1", "one"), ("X", "x"), ("2", "two")]},
            # startelvan kommer ~1 h före avspark: känd vid spelstopp om avspark <= stopp + 1 h
            "elva_före_stopp": int(datetime.fromisoformat(e["match"]["matchStart"]) <= stopp + timedelta(hours=1)),
            "jackpott": jackpott.get(omg, 0),
            "omsättning": np.log(u.omsättning.get(omg, np.nan)),
        })
    return pd.DataFrame(rader, index=m.index)


def xg_form() -> pd.DataFrame:
    """xG-skillnad (för minus emot) snitt senaste 5 ligamatcherna före matchen. Finns bara säsong 26/27."""
    a = pd.read_csv(DATA / "matcher_med_variabler.csv", low_memory=False).dropna(subset=["HxG"])
    a["Date"] = pd.to_datetime(a.Date)
    lång = pd.concat([pd.DataFrame({"i": a.index, "Date": a.Date, "Lag": a.HomeTeam, "xg": a.HxG - a.AxG, "hemma": 1}),
                      pd.DataFrame({"i": a.index, "Date": a.Date, "Lag": a.AwayTeam, "xg": a.AxG - a.HxG, "hemma": 0})])
    lång = lång.sort_values(["Date", "i"])
    lång["xgform"] = lång.groupby("Lag").xg.transform(lambda x: x.shift(1).rolling(5, min_periods=5).mean())
    h, b = lång[lång.hemma == 1].set_index("i"), lång[lång.hemma == 0].set_index("i")
    return pd.DataFrame({"Date": a.Date.dt.strftime("%Y-%m-%d"), "HomeTeam": a.HomeTeam, "AwayTeam": a.AwayTeam,
                         "xg1": h.xgform, "xg2": b.xgform})


def tecken_data() -> pd.DataFrame:
    m = pd.read_csv(DATA / "stryktipset_kopplad.csv", low_memory=False).dropna(subset=["FTR", "formdiff"])
    m = m.join(omgångsinfo(m)).merge(xg_form(), on=["Date", "HomeTeam", "AwayTeam"], how="left")
    inv = 1 / m[["AvgCH", "AvgCD", "AvgCA"]]
    m[["c1", "cX", "c2"]] = inv.div(inv.sum(1), axis=0).values  # stängningsodds, marginal borttagen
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
            "stängning": m[f"c{t}"], "lag": m[lag] if lag else "X", "tidningar": m[f"tidn{t}"],
            "elva_före_stopp": m.elva_före_stopp, "jackpott": m.jackpott, "omsättning": m.omsättning,
            "xg_form": (m[f"xg{t}"] - m[f"xg{'2' if t == '1' else '1'}"]) if lag else 0.0,
        })
        delar.append(d)
    L = pd.concat(delar, ignore_index=True)
    L["odds_mot_folk"] = logit(L.odds) - logit(L.folk)   # där oddsen och folket säger olika
    L["favorit"] = L.folk                                   # hur stort tecknet är streckat
    L["avvikelse"] = logit(L.folk) - logit(L.stängning)     # + = folket streckar mer än stängningsoddsen
    L["favorit_odds"] = logit(L.stängning)
    L["favorit_odds²"] = L.favorit_odds ** 2  # favoriteffekten är inte rak i log-odds
    L["jackpott_x_favorit"] = L.jackpott * L.favorit_odds
    return L


def ols(L: pd.DataFrame, faktorer: list[str]):
    """Folkets avvikelse från stängningsoddsen (log-odds). + = överstreckat. Standardiserade kontinuerliga faktorer."""
    L = L.dropna(subset=faktorer + ["avvikelse"])
    X = L[faktorer].astype(float)
    kont = [f for f in faktorer if X[f].nunique() > 2]
    X[kont] = (X[kont] - X[kont].mean()) / X[kont].std()
    return sm.OLS(L.avvikelse, sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": L.match}), len(L)


def folkets_avvikelse(L: pd.DataFrame) -> None:
    bas = ["favorit_odds", "favorit_odds²", "kryss", "borta"]
    print("\n3. Vad får folket att streckat mer/mindre än stängningsoddsen? (+ = överstreckat, log-odds)")
    res, n = ols(L, bas + ["tidningar", "jackpott", "jackpott_x_favorit", "omsättning", "storklubb",
                           "formskillnad", "målskillnad_form", "premier_league", "säsongsstart"])
    print(f"   {n // 3} matcher med tidningstips")
    print(tabell(res), "\n")

    lag = L[L.tecken != "X"]
    vanliga = lag.lag.value_counts()
    vanliga = vanliga[vanliga >= 40].index
    D = lag.assign(lag=lag.lag.where(lag.lag.isin(vanliga), "övriga"))
    dummies = pd.get_dummies(D.lag, prefix="", prefix_sep="").drop(columns="övriga").astype(float)
    res = sm.OLS(D.avvikelse, sm.add_constant(pd.concat([D[["favorit_odds", "favorit_odds²", "borta"]], dummies], axis=1))) \
        .fit(cov_type="cluster", cov_kwds={"groups": D.match})
    t = tabell(res).drop(["favorit_odds", "favorit_odds²", "borta"]).sort_values("koef", ascending=False)
    print(f"4. Per lag (minst 40 tecken), justerat för favoritstyrka och borta. + = svenskarna överstreckar laget")
    print(pd.concat([t.head(8), t.tail(5)]).to_string(), "\n")

    xg = L[L.datum >= "2026-07-01"]
    res, n = ols(xg, bas + ["formskillnad", "målskillnad_form", "xg_form"])
    print(f"5. xG-form (bara säsong 26/27, {n // 3} matcher). + = folket överstreckar laget i bra form av den sorten")
    print(tabell(res))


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

    folkets_avvikelse(L)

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
