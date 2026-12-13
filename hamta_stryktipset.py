"""Hämtar Stryktipsomgångar från Svenska Spels öppna API till data/stryktipset.csv.

Folkets streck = `svenskaFolket` vid spelstopp. Lagnamn översätts till football-datas.
Rå-JSON cachas i data/svs/ så att avslutade omgångar bara hämtas en gång.

Kör:  python hamta_stryktipset.py
"""
import json
import time
from datetime import datetime, timedelta
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://api.spela.svenskaspel.se/draw/1/stryktipset/draws/{}"
FÖRSTA = 4600  # juni 2019, före säsong 19/20
DATA = Path(__file__).parent / "data"
CACHE = DATA / "svs"

# Svenska Spel -> football-data (bara namn som skiljer sig)
NAMN = {
    "Accrington Stanley": "Accrington", "Bristol C": "Bristol City", "Bristol Rovers": "Bristol Rvs",
    "Burton Albion": "Burton", "Cambridge United": "Cambridge", "Fleetwood": "Fleetwood Town",
    "Manchester C": "Man City", "Manchester City": "Man City",
    "Manchester U": "Man United", "Manchester United": "Man United",
    "Newport": "Newport County", "Nottingham": "Nott'm Forest", "Oxford United": "Oxford",
    "Peterborough": "Peterboro", "Queens PR": "QPR", "Queens Park Rangers": "QPR",
    "Sheffield U": "Sheffield United", "Sheffield W": "Sheffield Weds", "Sutton Utd": "Sutton",
    "West Bromwich": "West Brom", "Wimbledon": "AFC Wimbledon", "Wolverhampton": "Wolves",
}


def omgång(nr: int, del_: str = "draw") -> dict | None:
    """del_="draw": matcher och streck. del_="result": officiell rad och utdelning."""
    fil = CACHE / (f"{nr}.json" if del_ == "draw" else f"{nr}_{del_}.json")
    if fil.exists():
        return json.loads(fil.read_text())
    url = API.format(nr) + ("" if del_ == "draw" else f"/{del_}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.load(r).get(del_)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    if d and (del_ == "result" or d.get("drawState") == "Finalized"):  # cacha bara färdiga omgångar
        fil.write_text(json.dumps(d))
    time.sleep(0.2)
    return d


def rader(d: dict) -> list[dict]:
    ut = []
    stopp = datetime.fromisoformat(d["regCloseTime"])
    for e in d["drawEvents"]:
        folk = e.get("svenskaFolket")
        # Uppskjuten match lottades i omgången; SvS visar det nya datumet, som annars kopplas till fel resultat
        uppskjuten = datetime.fromisoformat(e["match"]["matchStart"]) - stopp > timedelta(days=4)
        if e["cancelled"] or not folk or uppskjuten:
            continue
        lag = {p["type"]: NAMN.get(p["name"].strip(), p["name"].strip()) for p in e["match"]["participants"]}
        ut.append({
            # Svensk lokal tid; en match efter midnatt brittisk tid får fel datum mot football-data (sällsynt)
            "Date": e["match"]["matchStart"][:10], "HomeTeam": lag["home"], "AwayTeam": lag["away"],
            "folk1": int(folk["one"]), "folkX": int(folk["x"]), "folk2": int(folk["two"]),
            "Omgång": d["drawNumber"], "Match": e["eventNumber"], "SvSLiga": e["match"]["league"]["name"],
        })
    return ut


def utdelning(d: dict, res: dict) -> dict:
    rad = {"Omgång": d["drawNumber"], "omsättning": float(res["currentNetSale"].replace(",", ".")),
           "rad": "".join(e["outcome"] or "-" for e in sorted(res["events"], key=lambda e: e["eventNumber"]))}
    for e in d["drawEvents"]:
        f = e.get("svenskaFolket") or {}
        rad.update({f"folk{t}_{e['eventNumber']}": int(f[k]) for t, k in [("1", "one"), ("X", "x"), ("2", "two")] if k in f})
    for v in res["distribution"]:
        k = v["name"].split()[0]  # "13 rätt" -> "13"
        rad[f"u{k}"], rad[f"vinnare{k}"] = float(v["amount"].replace(",", ".")), v["winners"]
    return rad


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    alla, utd, nr, miss = [], [], FÖRSTA, 0
    while miss < 3:  # tre saknade nummer i rad = slut på omgångar
        d = omgång(nr)
        if d and d.get("drawEvents"):
            alla += rader(d)
            res = omgång(nr, "result") if d.get("drawState") == "Finalized" else None
            if res and not res.get("cancelled"):
                utd.append(utdelning(d, res))
            miss = 0
        else:
            miss += 1
        nr += 1
    df = pd.DataFrame(alla)
    df.to_csv(DATA / "stryktipset.csv", index=False)
    pd.DataFrame(utd).to_csv(DATA / "utdelning.csv", index=False)
    print(f"{df.Omgång.nunique()} omgångar, {len(df)} matcher -> data/stryktipset.csv")
    print(f"{len(utd)} omgångar med utdelning -> data/utdelning.csv")


if __name__ == "__main__":
    main()
