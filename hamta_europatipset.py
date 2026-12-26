"""Hämtar Europatipsets utdelning och streck till data/europatipset.csv (samma kolumner som utdelning.csv).

Kör:  python hamta_europatipset.py  (rå-JSON cachas i data/ep/)
"""
import concurrent.futures as cf
import json
import urllib.error
import urllib.request

import pandas as pd

from hamta_stryktipset import DATA, utdelning

API = "https://api.spela.svenskaspel.se/draw/1/europatipset/draws/{}"
CACHE = DATA / "ep"
FÖRSTA = 2150  # våren 2022, därifrån finns startodds


def hämta(nr: int) -> dict | None:
    fil = CACHE / f"{nr}.json"
    if fil.exists():
        return json.loads(fil.read_text())
    ut = {}
    for del_, url in [("draw", API.format(nr)), ("result", API.format(nr) + "/result")]:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                ut[del_] = json.load(r).get(del_)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        if del_ == "draw" and (ut["draw"] or {}).get("drawState") != "Finalized":
            return None
    fil.write_text(json.dumps(ut))
    return ut


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    rader, start = [], FÖRSTA
    with cf.ThreadPoolExecutor(5) as ex:
        while True:
            block = list(ex.map(hämta, range(start, start + 50)))
            if not any(block):
                break
            start += 50
            for d in filter(None, block):
                res = d["result"]
                if res and not res.get("cancelled") and res.get("distribution"):
                    rader.append(utdelning(d["draw"], res) | {"stopp": d["draw"]["regCloseTime"]})
    assert len(rader) > 300, len(rader)
    pd.DataFrame(rader).to_csv(DATA / "europatipset.csv", index=False)
    print(f"{len(rader)} omgångar -> data/europatipset.csv")


if __name__ == "__main__":
    main()
