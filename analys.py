"""Stryktipset-analys: utfall (1/X/2) mot hemmaplan, odds före match och form.

Steg 1 (fungerar direkt): engelska ligor från football-data.co.uk, där de flesta
Stryktipsmatcher spelas. Steg 2: lägg Stryktipsrader i data/stryktipset.csv
(kolumner: Date,HomeTeam,AwayTeam,folk1,folkX,folk2) så kopplas de på.

Kör:  python analys.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

LIGOR = ["E0", "E1", "E2", "E3"]  # Premier League, Championship, League One, League Two
SÄSONGER = ["1213", "1314", "1415", "1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
FORM_N = 5
DATA = Path(__file__).parent / "data"


def hämta() -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    delar = []
    for s in SÄSONGER:
        for liga in LIGOR:
            fil = DATA / f"{liga}_{s}.csv"
            if not fil.exists():
                url = f"https://www.football-data.co.uk/mmz4281/{s}/{liga}.csv"
                pd.read_csv(url, encoding="latin-1").to_csv(fil, index=False)
            df = pd.read_csv(fil)
            df["Liga"], df["Säsong"] = liga, s
            delar.append(df)
    df = pd.concat(delar, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    # Före 2019/20 hette snittodds BbAv*, och marknadssnitt vid stängning saknas: Pinnacles stängningsodds (PSC*)
    for ny, gammal in [*[(f"Avg{t}", f"BbAv{t}") for t in "HDA"], ("Avg>2.5", "BbAv>2.5"), ("Avg<2.5", "BbAv<2.5"),
                       *[(f"AvgC{t}", f"PSC{t}") for t in "HDA"]]:
        if gammal in df:
            df[ny] = df.get(ny, pd.Series(np.nan, index=df.index)).fillna(df[gammal])
    # Oddssnitt före match; faller tillbaka på Bet365 om snitt saknas
    for t in "HDA":
        df[f"O{t}"] = df.get(f"Avg{t}", pd.Series(np.nan, index=df.index)).fillna(df[f"B365{t}"])
    return df.dropna(subset=["FTR", "OH", "OD", "OA"]).sort_values("Date").reset_index(drop=True)


def implicita_sannolikheter(df: pd.DataFrame) -> pd.DataFrame:
    inv = 1 / df[["OH", "OD", "OA"]]
    p = inv.div(inv.sum(axis=1), axis=0)  # tar bort bookmakerns marginal
    df["p1"], df["pX"], df["p2"] = p["OH"], p["OD"], p["OA"]
    return df


def form(df: pd.DataFrame) -> pd.DataFrame:
    """Poäng och målskillnad snitt senaste FORM_N matcherna FÖRE matchen (inget framtidsläckage)."""
    hem = pd.DataFrame({"i": df.index, "Date": df.Date, "Lag": df.HomeTeam,
                        "Poäng": df.FTR.map({"H": 3, "D": 1, "A": 0}), "MS": df.FTHG - df.FTAG})
    bor = pd.DataFrame({"i": df.index, "Date": df.Date, "Lag": df.AwayTeam,
                        "Poäng": df.FTR.map({"A": 3, "D": 1, "H": 0}), "MS": df.FTAG - df.FTHG})
    lång = pd.concat([hem.assign(Hemma=True), bor.assign(Hemma=False)]).sort_values(["Date", "i"])
    g = lång.groupby("Lag")
    for k in ["Poäng", "MS"]:
        lång[f"form_{k}"] = g[k].transform(lambda s: s.shift(1).rolling(FORM_N, min_periods=FORM_N).mean())
    h = lång[lång.Hemma].set_index("i")
    b = lång[~lång.Hemma].set_index("i")
    df["form1_p"], df["form2_p"] = h["form_Poäng"], b["form_Poäng"]
    df["form1_ms"], df["form2_ms"] = h["form_MS"], b["form_MS"]
    df["formdiff"] = df.form1_p - df.form2_p
    return df


def analysera(df: pd.DataFrame) -> None:
    df = df.dropna(subset=["formdiff"]).copy()
    df["utfall"] = df.FTR.map({"H": "1", "D": "X", "A": "2"})
    print(f"{len(df)} matcher\n")

    print("Utfall totalt (hemmaplanens effekt):")
    print(df.utfall.value_counts(normalize=True).reindex(["1", "X", "2"]).round(3), "\n")

    df["p1_grupp"] = pd.cut(df.p1, [0, .2, .3, .4, .5, .6, .7, 1])
    tab = df.groupby("p1_grupp", observed=True).agg(
        n=("utfall", "size"),
        odds_1=("p1", "mean"), faktiskt_1=("utfall", lambda s: (s == "1").mean()),
        odds_X=("pX", "mean"), faktiskt_X=("utfall", lambda s: (s == "X").mean()),
        odds_2=("p2", "mean"), faktiskt_2=("utfall", lambda s: (s == "2").mean()))
    print("Oddsens sannolikhet mot faktiskt utfall, per hemmasannolikhet:")
    print(tab.round(3), "\n")

    df["form_grupp"] = pd.cut(df.formdiff, [-3, -1, -.4, .4, 1, 3])
    print("Utfall per formskillnad (hemma minus borta, poäng/match):")
    print(pd.crosstab(df.form_grupp, df.utfall, normalize="index")[["1", "X", "2"]].round(3), "\n")

    # Tillför formen något utöver oddsen? 0=1, 1=X, 2=2
    df["y"] = df.utfall.map({"1": 0, "X": 1, "2": 2})
    df["logit_p1"] = np.log(df.p1 / df.p2)
    m = smf.mnlogit("y ~ logit_p1 + pX + formdiff", df).fit(disp=False)
    print("Multinomial logit (bas = 1). Formdiff nära 0 => oddsen har redan prisat in formen:")
    res = pd.concat({"koef": m.params, "p-värde": m.pvalues}, axis=1).round(3)
    res.columns = [f"{a} ({'X' if b == 0 else '2'} vs 1)" for a, b in res.columns]
    print(res)

    df.to_csv(DATA / "matcher_med_variabler.csv", index=False)


def koppla_stryktipset(df: pd.DataFrame) -> None:
    fil = DATA / "stryktipset.csv"
    if not fil.exists():
        print(f"\n(Ingen {fil.name} ännu – lägg dit Stryktipsraderna för att jämföra mot folkets streck.)")
        return
    st = pd.read_csv(fil, parse_dates=["Date"])
    # shortcut: kräver samma lagnamn som football-data; lägg in en namnöversättning när det skaver
    m = st.merge(df, on=["Date", "HomeTeam", "AwayTeam"], how="left")
    print(f"\nStryktipset: {m.FTR.notna().sum()}/{len(m)} matcher kopplade.")
    for t, p in [("1", "p1"), ("X", "pX"), ("2", "p2")]:
        m[f"värde{t}"] = m[p] - m[f"folk{t}"] / 100  # >0: folket understreckar
    m.to_csv(DATA / "stryktipset_kopplad.csv", index=False)
    folkets_fel(m[m.FTR.notna()])


def folkets_fel(m: pd.DataFrame) -> None:
    """När överstreckar folket? En rad per tecken: folkets streck, oddsens sannolikhet, faktiskt utfall."""
    utfall = m.FTR.map({"H": "1", "D": "X", "A": "2"})
    L = pd.concat([pd.DataFrame({"tecken": t, "folk": m[f"folk{t}"] / 100, "odds": m[p],
                                 "faktiskt": (utfall == t).astype(int), "formdiff": m.formdiff * (1 if t == "1" else -1)})
                   for t, p in [("1", "p1"), ("X", "pX"), ("2", "p2")]], ignore_index=True)
    brier = {k: ((L[k] - L.faktiskt) ** 2).mean() for k in ["folk", "odds"]}
    print(f"\nBrier (lägre = bättre): folket {brier['folk']:.4f}, oddsen {brier['odds']:.4f}")

    def tabell(grupp, rubrik, data=L):
        print(f"\n{rubrik}")
        print(data.groupby(grupp, observed=True)[["folk", "odds", "faktiskt"]]
              .agg(["mean"]).droplevel(1, axis=1).assign(n=data.groupby(grupp, observed=True).size()).round(3))

    tabell("tecken", "Per tecken:")
    tabell(pd.cut(L.folk - L.odds, [-1, -.1, -.05, -.02, .02, .05, .1, 1]),
           "Folkets streck minus oddsen (>0 = överstreckat). Följer utfallet folket eller oddsen?")
    tabell(pd.cut(L.odds, [0, .15, .3, .45, .6, .75, 1]), "Per oddsens sannolikhet (favoritstyrka):")
    lag = L[L.tecken != "X"]
    tabell(pd.cut(lag.formdiff, [-3, -1, -.4, .4, 1, 3]),
           "Per formskillnad för laget som streckas (eget lag minus motstånd, poäng/match):", lag)


if __name__ == "__main__":
    df = form(implicita_sannolikheter(hämta()))
    analysera(df)
    koppla_stryktipset(df)
