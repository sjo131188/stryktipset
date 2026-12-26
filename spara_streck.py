"""Sparar folkets streck och oddsen för öppna omgångar. Strecken går inte att få i efterhand.

Lägger till rader i data/streck.csv. Kör: python spara_streck.py  (gärna en gång i timmen)
"""
import csv
import json
import urllib.request
from datetime import datetime
from pathlib import Path

API = "https://api.spela.svenskaspel.se/draw/1/{}/draws"
FIL = Path(__file__).parent / "data" / "streck.csv"
FÄLT = ["tid", "spel", "omgång", "spelstopp", "omsättning", "match", "beskrivning",
        "folk1", "folkX", "folk2", "odds1", "oddsX", "odds2"]


def ögonblick(spel: str) -> list[dict]:
    req = urllib.request.Request(API.format(spel), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        draws = json.load(r)["draws"]
    tid = datetime.now().astimezone().isoformat(timespec="seconds")
    ut = []
    for d in draws:
        if d.get("drawState") != "Open":
            continue
        for e in d["drawEvents"]:
            rad = {"tid": tid, "spel": spel, "omgång": d["drawNumber"], "spelstopp": d["regCloseTime"],
                   "omsättning": str(d.get("currentNetSale") or "").replace(",", "."),
                   "match": e["eventNumber"], "beskrivning": e.get("eventDescription")}
            for pre, k in [("folk", "svenskaFolket"), ("odds", "odds")]:  # saknas tidigt i veckan: tomt
                v = e.get(k) or {}
                rad.update({pre + t: str(v.get(n) or "").replace(",", ".") for t, n in
                            [("1", "one"), ("X", "x"), ("2", "two")]})
            ut.append(rad)
    return ut


def main() -> None:
    rader = [r for spel in ["stryktipset", "europatipset"] for r in ögonblick(spel)]
    assert len(rader) % 13 == 0, f"väntade 13 matcher per omgång, fick {len(rader)} rader"  # API:t kan ändras
    FIL.parent.mkdir(exist_ok=True)
    ny = not FIL.exists()
    with FIL.open("a", newline="") as f:
        w = csv.DictWriter(f, FÄLT)
        if ny:
            w.writeheader()
        w.writerows(rader)
    print(f"{len(rader)} rader -> {FIL}")


if __name__ == "__main__":
    main()
