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


def omgång(nr: int) -> dict | None:
    fil = CACHE / f"{nr}.json"
    if fil.exists():
        return json.loads(fil.read_text())
    req = urllib.request.Request(API.format(nr), headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.load(r).get("draw")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    if d and d.get("drawState") == "Finalized":  # cacha bara färdiga omgångar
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
            "Omgång": d["drawNumber"], "SvSLiga": e["match"]["league"]["name"],
        })
    return ut


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    alla, nr, miss = [], FÖRSTA, 0
    while miss < 3:  # tre saknade nummer i rad = slut på omgångar
        d = omgång(nr)
        if d and d.get("drawEvents"):
            alla += rader(d)
            miss = 0
        else:
            miss += 1
        nr += 1
    df = pd.DataFrame(alla)
    df.to_csv(DATA / "stryktipset.csv", index=False)
    print(f"{df.Omgång.nunique()} omgångar, {len(df)} matcher -> data/stryktipset.csv")


if __name__ == "__main__":
    main()
