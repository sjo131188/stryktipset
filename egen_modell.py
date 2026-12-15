"""Egen målmodell: lagstyrkor + egna variabler -> förväntade mål -> COM-Poisson med fler kryss -> 1X2.

Lager 1 (förväntade mål), Poisson-regression med tidsviktning (nyare matcher väger mer):
  log mu_hemma = konstant + hemmafördel + anfall[hemma] - försvar[borta] + beta * (variabler hemma minus borta)
  log mu_borta = konstant               + anfall[borta] - försvar[hemma] + beta * (variabler borta minus hemma)
Lager 2: COM-Poisson med fler kryss (fordelning.py) gör om förväntade mål till 1X2.

Ingen framtidsläckage: modellen anpassas om varje vecka på matcher före veckan och förutspår veckan.
  träning   19/20–21/22   (nu, theta för COM-Poisson)
  validering 22/23–23/24  (tidsviktning, vilka variabler, blandningsvikt mot oddsen)
  test      24/25–        (körs en gång med valen från valideringen)

Kräver data/matcher_med_variabler.csv (analys.py).  Kör: python egen_modell.py  (~ några minuter)
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize_scalar

import fordelning as fd

DATA = fd.DATA
TRÄNING, VALIDERING = 2122, 2324  # sista säsong i respektive period
HALVERING = [180, 365, 730]       # dagar tills en match väger hälften, provas på validering
VARIABLER = {"inga": [], "form": ["form"], "form + flytt": ["form", "uppflyttad", "nedflyttad"]}
RIDGE = 1.0                       # liten bestraffning på lagstyrkor (identifiering, lag med få matcher)
ALFA = [1.0, 0.5, 0.25, 0.0]      # vikt på mål mot skott på mål i det modellen anpassas på (1 = bara mål)


def läs() -> pd.DataFrame:
    a = pd.read_csv(DATA / "matcher_med_variabler.csv", low_memory=False) \
        .dropna(subset=["FTHG", "FTAG", "AvgH", "AvgCH"]).copy()
    a["Date"] = pd.to_datetime(a.Date)
    a["Säsong"] = a.Säsong.astype(int)
    a = a.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
    nivå = a.Liga.str[1].astype(int)  # E0 = 0 (högst) ... E3 = 3

    # Upp-/nedflyttad: ligan skiljer sig från förra säsongen. Gäller lagets första 10 ligamatcher.
    lag_liga = pd.concat([pd.DataFrame({"Lag": a.HomeTeam, "Säsong": a.Säsong, "nivå": nivå}),
                          pd.DataFrame({"Lag": a.AwayTeam, "Säsong": a.Säsong, "nivå": nivå})]) \
        .groupby(["Lag", "Säsong"]).nivå.first()
    säsonger = sorted(a.Säsong.unique())
    förra = {s: p for p, s in zip(säsonger, säsonger[1:])}

    def flytt(lag, s):
        nu = lag_liga[(lag, s)]
        if s not in förra:
            return 0, 0
        före = lag_liga.get((lag, förra[s]), 4)  # saknas förra säsongen: kom från National League
        return int(nu < före), int(nu > före)
    för_säsong = {}
    for kol in ["HomeTeam", "AwayTeam"]:
        upp, ned = zip(*[flytt(l, s) for l, s in zip(a[kol], a.Säsong)])
        för_säsong[kol] = (np.array(upp), np.array(ned))
    antal = pd.concat([pd.DataFrame({"i": a.index, "Lag": a.HomeTeam, "Säsong": a.Säsong, "h": 1}),
                       pd.DataFrame({"i": a.index, "Lag": a.AwayTeam, "Säsong": a.Säsong, "h": 0})]) \
        .sort_values("i")
    antal["nr"] = antal.groupby(["Lag", "Säsong"]).cumcount()
    tidig = {h: antal[antal.h == h].set_index("i").nr.reindex(a.index).values < 10 for h in (1, 0)}
    a["upp1"], a["ned1"] = (x * tidig[1] for x in för_säsong["HomeTeam"])
    a["upp2"], a["ned2"] = (x * tidig[0] for x in för_säsong["AwayTeam"])
    a["form1"], a["form2"] = a.form1_ms.fillna(0), a.form2_ms.fillna(0)
    return a


def design(a: pd.DataFrame, lag: dict, variabler: list[str], alfa: float = 1.0,
           k: float = 0.32) -> tuple[sp.csr_matrix, np.ndarray]:
    """Två rader per match (hemma, borta). Kolumner: konstant, hemma, anfall[lag], försvar[lag], variabler.
    Det som förklaras: alfa * mål + (1 - alfa) * k * skott på mål (k = mål per skott på mål).
    Skott är stabilare än mål och säger mer om lagets verkliga styrka."""
    n, L = len(a), len(lag)
    hi, bi = a.HomeTeam.map(lag).values, a.AwayTeam.map(lag).values
    namn = {"form": ("form1", "form2"), "uppflyttad": ("upp1", "upp2"), "nedflyttad": ("ned1", "ned2")}
    rader, kol, val = [], [], []

    def lägg(r, c, v):
        rader.append(r); kol.append(c); val.append(v)
    r_h, r_b = np.arange(n), np.arange(n) + n
    for r in (r_h, r_b):
        lägg(r, np.zeros(n, int), np.ones(n))
    lägg(r_h, np.ones(n, int), np.ones(n))
    lägg(r_h, 2 + hi, np.ones(n)); lägg(r_h, 2 + L + bi, -np.ones(n))
    lägg(r_b, 2 + bi, np.ones(n)); lägg(r_b, 2 + L + hi, -np.ones(n))
    for j, v in enumerate(variabler):
        x1, x2 = a[namn[v][0]].values.astype(float), a[namn[v][1]].values.astype(float)
        lägg(r_h, np.full(n, 2 + 2 * L + j), x1 - x2)
        lägg(r_b, np.full(n, 2 + 2 * L + j), x2 - x1)
    X = sp.csr_matrix((np.concatenate(val), (np.concatenate(rader), np.concatenate(kol))),
                      shape=(2 * n, 2 + 2 * L + len(variabler)))
    mål = np.concatenate([a.FTHG.values, a.FTAG.values]).astype(float)
    skott = np.concatenate([a.HST.fillna(a.FTHG / k).values, a.AST.fillna(a.FTAG / k).values]).astype(float)
    return X, alfa * mål + (1 - alfa) * k * skott


def anpassa(X, y, w, L, start=None, iter_=25) -> tuple[np.ndarray, np.ndarray]:
    """Viktad Poisson-regression med ridge på lagstyrkorna (IRLS). Returnerar koefficienter och kovarians."""
    p = X.shape[1]
    straff = np.zeros(p)
    straff[2:2 + 2 * L] = RIDGE
    b = np.zeros(p) if start is None else start.copy()
    if start is None:
        b[0] = np.log(y @ w / w.sum())
    for _ in range(iter_):
        eta = X @ b
        mu = np.exp(eta)
        W = w * mu
        H = (X.T @ X.multiply(W[:, None])).toarray() + np.diag(straff)
        g = X.T @ (w * (y - mu)) - straff * b
        steg = np.linalg.solve(H, g)
        b += steg
        if np.abs(steg).max() < 1e-6:
            break
    return b, np.linalg.inv(H)


def x12(g: np.ndarray) -> np.ndarray:
    return np.stack([np.tril(g, -1).sum((1, 2)), np.trace(g, axis1=1, axis2=2), np.triu(g, 1).sum((1, 2))], 1)


def gå_framåt(a, från, halvering, variabler, nu, theta, alfa=1.0, k=0.32) -> np.ndarray:
    """Förutsäg 1X2 för alla matcher från säsong `från`, vecka för vecka, med modell anpassad på tidigare matcher."""
    lag = {t: i for i, t in enumerate(sorted(set(a.HomeTeam) | set(a.AwayTeam)))}
    X, y = design(a, lag, variabler, alfa, k)
    n = len(a)
    vecka = a.Date.dt.to_period("W-MON")
    P = np.full((n, 3), np.nan)
    b = None
    for v in vecka[a.Säsong >= från].unique():
        test = np.where(vecka == v)[0]
        tr = np.where(a.Date < a.Date[test].min())[0]
        assert a.Date[tr].max() < a.Date[test].min()  # ingen framtidsläckage
        dagar = (a.Date[test].min() - a.Date[tr]).dt.days.values
        w = np.concatenate([0.5 ** (dagar / halvering)] * 2)
        rad = np.concatenate([tr, tr + n])
        b, _ = anpassa(X[rad], y[rad], w, len(lag), start=b, iter_=8 if b is not None else 25)
        mu = np.exp(X[np.concatenate([test, test + n])] @ b)
        P[test] = x12(fd.rutnät(mu[:len(test)], mu[len(test):], nu=nu, theta=theta))
    return P


def logloss(P, y) -> np.ndarray:
    return -np.log(P[np.arange(len(y)), y])


def blanda(odds, modell, w):
    p = odds ** (1 - w) * modell ** w
    return p / p.sum(1, keepdims=True)


def jämför(namn, ref, P, y):
    d = logloss(P, y) - logloss(ref, y)
    print(f"  {namn:34} {logloss(P, y).mean():.4f}   mot oddsen {d.mean():+.4f} ± {2 * d.std() / np.sqrt(len(d)):.4f}")


def main() -> None:
    a = läs()
    y = np.select([a.FTHG > a.FTAG, a.FTHG == a.FTAG], [0, 1], 2)
    inv = 1 / a[["AvgH", "AvgD", "AvgA"]].values
    odds = inv / inv.sum(1, keepdims=True)
    inv = 1 / a[["AvgCH", "AvgCD", "AvgCA"]].values
    stäng = inv / inv.sum(1, keepdims=True)

    tr = (a.Säsong <= TRÄNING).values
    lh, la = fd.förväntade_mål(a[tr])
    nu, theta = fd.kombinerad(lh, la, a.FTHG[tr].clip(upper=10).astype(int).values,
                              a.FTAG[tr].clip(upper=10).astype(int).values)
    k = (a.FTHG[tr].sum() + a.FTAG[tr].sum()) / (a.HST[tr].sum() + a.AST[tr].sum())
    print(f"Från träningsperioden: COM-Poisson nu {nu:.3f}, theta {theta:.3f}; {k:.3f} mål per skott på mål\n")

    # Validering: välj tidsviktning och variabler
    val = ((a.Säsong > TRÄNING) & (a.Säsong <= VALIDERING)).values
    print(f"Validering 22/23–23/24 ({val.sum()} matcher), log-loss 1X2 (lägre = bättre), oddsen {logloss(odds[val], y[val]).mean():.4f}:")
    bäst, prognos = None, {}
    före_val = a[a.Säsong <= VALIDERING].reset_index(drop=True)
    print(f"  {'':41}" + "".join(f"alfa {al:<5}" for al in ALFA) + "  (alfa = vikt på mål, resten skott på mål)")
    for hv in HALVERING:
        for vn, vs in VARIABLER.items():
            rad = []
            for al in ALFA:
                P = gå_framåt(före_val, TRÄNING + 101, hv, vs, nu, theta, al, k)[val[:len(före_val)]]
                ll = logloss(P, y[val]).mean()
                rad.append(ll)
                prognos[(hv, vn, al)] = P
                if bäst is None or ll < bäst[0]:
                    bäst = (ll, hv, vn, al)
            print(f"  halvering {hv:>3} dagar, variabler {vn:13} " + "".join(f"{x:<11.4f}" for x in rad))
    _, hv, vn, al = bäst
    w = minimize_scalar(lambda x: logloss(blanda(odds[val], prognos[(hv, vn, al)], x), y[val]).mean(),
                        bounds=(-0.5, 1.5), method="bounded").x
    print(f"Valt: halvering {hv} dagar, variabler '{vn}', alfa {al}. Blandningsvikt för modellen: {w:.2f} "
          "(0 = bara oddsen)\n")

    # Koefficienter, anpassade på allt före testperioden
    före = a[a.Säsong <= VALIDERING].reset_index(drop=True)
    lag = {t: i for i, t in enumerate(sorted(set(a.HomeTeam) | set(a.AwayTeam)))}
    X, yy = design(före, lag, VARIABLER[vn], al, k)
    dagar = (före.Date.max() - före.Date).dt.days.values
    b, cov = anpassa(X, yy, np.concatenate([0.5 ** (dagar / hv)] * 2), len(lag))
    se = np.sqrt(np.diag(cov))
    namn = ["konstant", "hemmafördel"] + VARIABLER[vn]
    idx = [0, 1] + list(range(2 + 2 * len(lag), X.shape[1]))
    print("Koefficienter (log förväntade mål; exp(koef) = faktor på förväntade mål):")
    for nm, i in zip(namn, idx):
        print(f"  {nm:12} {b[i]:+.3f} ± {2 * se[i]:.3f}   faktor {np.exp(b[i]):.3f}")
    styrka = pd.Series(b[2:2 + len(lag)] + b[2 + len(lag):2 + 2 * len(lag)], index=list(lag))
    print("  Starkast (anfall + försvar):", ", ".join(f"{t} {v:+.2f}" for t, v in styrka.nlargest(5).items()), "\n")

    # Test: körs en gång
    te = (a.Säsong > VALIDERING).values
    P = gå_framåt(a, VALIDERING + 101, hv, VARIABLER[vn], nu, theta, al, k)[te]
    P_mål = gå_framåt(a, VALIDERING + 101, hv, VARIABLER[vn], nu, theta, 1.0, k)[te]  # samma utan skott
    print(f"Test 24/25– ({te.sum()} matcher). Log-loss 1X2 och skillnad mot fredagsoddsen (± 2 standardfel):")
    for nm, Q in [("fredagsodds", odds[te]), ("egen modell, bara mål", P_mål), (f"egen modell, alfa {al}", P), (f"blandning (vikt {w:.2f})", blanda(odds[te], P, w)),
                  ("stängningsodds", stäng[te])]:
        jämför(nm, odds[te], Q, y[te])
    print("\nPer liga (egen modell minus fredagsodds, negativt = modellen bättre):")
    for liga in sorted(a.Liga.unique()):
        i = (a.Liga[te] == liga).values
        d = logloss(P[i], y[te][i]) - logloss(odds[te][i], y[te][i])
        print(f"  {liga}: {d.mean():+.4f} ± {2 * d.std() / np.sqrt(i.sum()):.4f} ({i.sum()} matcher)")
    pd.DataFrame(P, columns=["m1", "mX", "m2"], index=a.index[te]).join(a[["Date", "HomeTeam", "AwayTeam"]]) \
        .to_csv(DATA / "egen_modell_test.csv", index=False)


if __name__ == "__main__":
    main()
