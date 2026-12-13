# Stryktipset-analys

Hur Stryktipsmatcher slutar (1/X/2) beroende på hemmaplan, odds före matchen och lagens form.

Data: resultat och odds från [football-data.co.uk](https://www.football-data.co.uk/) (engelska ligor E0–E3).

```
pip install -r requirements.txt
python analys.py
```

Folkets streck: `python hamta_stryktipset.py` hämtar alla Stryktipsomgångar sedan 2019 från Svenska Spels öppna API till `data/stryktipset.csv` (`Date,HomeTeam,AwayTeam,folk1,folkX,folk2,Omgång,SvSLiga`). Kör den före `analys.py` för att jämföra oddsens sannolikhet med folkets streck.
