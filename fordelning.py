"""Vilken fördelning passar matchresultaten bäst? Poisson, negativ binomial eller Dixon-Coles.

Förväntade mål per lag räknas fram ur oddsen för varje match (1X2 ger styrkeförhållandet,
över/under 2,5 mål ger totalen). Sedan jämförs hur sannolika de faktiska resultaten är under
varje fördelning. Dixon-Coles justerar sannolikheten för 0-0, 1-0, 0-1 och 1-1 (parameter rho).
Negativ binomial tillåter större spridning än Poisson (parameter alfa, varians = mu + alfa*mu^2).

Kräver data/matcher_med_variabler.csv (analys.py).  Kör: python fordelning.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson

DATA = Path(__file__).parent / "data"
MAX = 11  # mål 0..10 per lag


def bisektion(f, lo, hi, n=60):
    """Vektoriserad bisektion för monotont växande f."""
    lo, hi = np.full_like(f(lo), lo), np.full_like(f(lo), hi)
    for _ in range(n):
        mid = (lo + hi) / 2
        upp = f(mid) < 0
        lo, hi = np.where(upp, mid, lo), np.where(upp, hi, mid)
    return (lo + hi) / 2


def förväntade_mål(a: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    inv = 1 / a[["AvgH", "AvgD", "AvgA"]].values
    p = inv / inv.sum(1, keepdims=True)
    ou = 1 / a[["Avg>2.5", "Avg<2.5"]].values
    över = ou[:, 0] / ou.sum(1)
    # Totalt antal mål ~ Poisson(mu): P(> 2,5) växer med mu
    mu = bisektion(lambda m: (1 - poisson.cdf(2, m)) - över, 0.2, 8.0)
    k = np.arange(MAX)

    def skillnad(s):  # P(hemma) - P(borta) växer med hemmalagets andel s av målen
        ph, pa = poisson.pmf(k, (s * mu)[:, None]), poisson.pmf(k, ((1 - s) * mu)[:, None])
        g = ph[:, :, None] * pa[:, None, :]
        return np.tril(g, -1).sum((1, 2)) - np.triu(g, 1).sum((1, 2)) - (p[:, 0] - p[:, 2])
    s = bisektion(skillnad, 0.02, 0.98)
    return s * mu, (1 - s) * mu


def rutnät(lh, la, alfa=0.0, rho=0.0, theta=0.0) -> np.ndarray:
    """P(hemmamål, bortamål) för varje match, form (n, MAX, MAX)."""
    k = np.arange(MAX)
    if alfa > 0:  # negativ binomial: n = 1/alfa, p = n/(n+mu)
        ph, pa = (nbinom.pmf(k, 1 / alfa, (1 / alfa) / (1 / alfa + lam[:, None])) for lam in (lh, la))
    else:
        ph, pa = poisson.pmf(k, lh[:, None]), poisson.pmf(k, la[:, None])
    g = ph[:, :, None] * pa[:, None, :]
    if rho:
        g[:, 0, 0] *= 1 - lh * la * rho
        g[:, 0, 1] *= 1 + lh * rho
        g[:, 1, 0] *= 1 + la * rho
        g[:, 1, 1] *= 1 - rho
    if theta:  # alla oavgjorda resultat (0-0, 1-1, 2-2 ...) blir (1 + theta) gånger vanligare
        g[:, np.arange(MAX), np.arange(MAX)] *= 1 + theta
    return g / g.sum((1, 2), keepdims=True)


def loglik(g, h, a) -> float:
    return np.log(np.clip(g[np.arange(len(h)), h, a], 1e-12, None)).mean()


def main() -> None:
    a = pd.read_csv(DATA / "matcher_med_variabler.csv", low_memory=False) \
        .dropna(subset=["FTHG", "FTAG", "AvgH", "Avg>2.5"]).reset_index(drop=True)
    h, b = a.FTHG.clip(upper=MAX - 1).astype(int).values, a.FTAG.clip(upper=MAX - 1).astype(int).values
    lh, la = förväntade_mål(a)
    print(f"{len(a)} matcher. Förväntade mål ur oddsen: hemma {lh.mean():.2f} (faktiskt {h.mean():.2f}), "
          f"borta {la.mean():.2f} (faktiskt {b.mean():.2f})\n")

    alfa = minimize_scalar(lambda x: -loglik(rutnät(lh, la, alfa=x), h, b), bounds=(1e-4, 1), method="bounded").x
    rho = minimize_scalar(lambda x: -loglik(rutnät(lh, la, rho=x), h, b), bounds=(-0.3, 0.3), method="bounded").x
    theta = minimize_scalar(lambda x: -loglik(rutnät(lh, la, theta=x), h, b), bounds=(-0.3, 0.5), method="bounded").x
    modeller = {"Poisson": rutnät(lh, la), f"Negativ binomial (alfa {alfa:.3f})": rutnät(lh, la, alfa=alfa),
                f"Dixon-Coles (rho {rho:.3f})": rutnät(lh, la, rho=rho),
                f"Uppblåst kryss (theta {theta:.3f})": rutnät(lh, la, theta=theta)}

    oddsX = (1 / a.AvgD) / (1 / a[["AvgH", "AvgD", "AvgA"]]).sum(axis=1)
    utfall = np.sign(h - b)
    print("Log-likelihood per match för exakt resultat (högre = bättre), och kryss:")
    bas = loglik(modeller["Poisson"], h, b)
    for namn, g in modeller.items():
        ll = loglik(g, h, b)
        pX = np.trace(g, axis1=1, axis2=2)
        print(f"  {namn:28} {ll:.5f} (skillnad mot Poisson {ll - bas:+.5f}, totalt {len(a) * (ll - bas):+.1f})  "
              f"kryss: modell {pX.mean():.3f}")
    print(f"  {'Faktiskt kryss':28} {(utfall == 0).mean():.3f}, oddsen säger {oddsX.mean():.3f}")

    print("\nVanliga resultat, andel matcher (modell mot faktiskt):")
    tab = {f"{i}-{j}": {n: g[:, i, j].mean() for n, g in modeller.items()} | {"faktiskt": ((h == i) & (b == j)).mean()}
           for i, j in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 0), (0, 2), (2, 2), (3, 3)]}
    t = pd.DataFrame(tab).T
    t.columns = [c.split(" (")[0] for c in t.columns]
    print(t.round(4).to_string())

    # Överanpassning? Anpassa på äldre säsonger, testa på nyare, och se om theta håller per säsong
    säsong = a.Säsong.astype(int).values
    tr, te = säsong <= 2324, säsong > 2324
    def anpassa(i, **fast):
        k, (lo, hi) = next(iter(fast.items()))
        return minimize_scalar(lambda x: -loglik(rutnät(lh[i], la[i], **{k: x}), h[i], b[i]), bounds=(lo, hi),
                               method="bounded").x
    par = {"alfa": anpassa(tr, alfa=(1e-4, 1)), "rho": anpassa(tr, rho=(-.3, .3)), "theta": anpassa(tr, theta=(-.3, .5))}
    bas_te = loglik(rutnät(lh[te], la[te]), h[te], b[te])
    print(f"\nTest: anpassat på säsong 19/20–23/24 ({tr.sum()} matcher), testat på 24/25–26/27 ({te.sum()} matcher):")
    for k, v in par.items():
        ll = loglik(rutnät(lh[te], la[te], **{k: v}), h[te], b[te])
        pX = np.trace(rutnät(lh[te], la[te], **{k: v}), axis1=1, axis2=2).mean()
        print(f"  {k} = {v:.3f}: skillnad mot Poisson på testdata totalt {te.sum() * (ll - bas_te):+.1f}, kryss {pX:.3f}")
    print(f"  faktiskt kryss på testdata {(h[te] == b[te]).mean():.3f}, Poisson {np.trace(rutnät(lh[te], la[te]), axis1=1, axis2=2).mean():.3f}")
    print("\nTheta anpassad per säsong (0 = Poisson räcker), och faktiskt kryss minus Poisson:")
    for s_ in sorted(set(säsong)):
        i = säsong == s_
        pois = np.trace(rutnät(lh[i], la[i]), axis1=1, axis2=2).mean()
        print(f"  {s_}: theta {anpassa(i, theta=(-.3, .5)):+.3f}, kryss faktiskt {(h[i] == b[i]).mean():.3f} "
              f"Poisson {pois:.3f} (±{2 * np.sqrt(pois * (1 - pois) / i.sum()):.3f}), {i.sum()} matcher")

    tot = h + b
    print(f"\nTotalt antal mål: varians/medel = {tot.var() / tot.mean():.2f} "
          f"(Poisson utan styrkeskillnader ger 1; skillnaden i förväntade mål mellan matcher förklarar "
          f"{np.var(lh + la) / tot.mean():.2f})")


if __name__ == "__main__":
    main()
