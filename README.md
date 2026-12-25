# Stryktipset-analys

Hur Stryktipsmatcher slutar (1/X/2) beroende på hemmaplan, odds före matchen och lagens form.

Data: resultat och odds från [football-data.co.uk](https://www.football-data.co.uk/) (engelska ligor E0–E3).

```
pip install -r requirements.txt
python analys.py
```

Folkets streck: `python hamta_stryktipset.py` hämtar alla Stryktipsomgångar sedan 2019 från Svenska Spels öppna API till `data/stryktipset.csv` (`Date,HomeTeam,AwayTeam,folk1,folkX,folk2,Omgång,SvSLiga`). Kör den före `analys.py` för att jämföra oddsens sannolikhet med folkets streck.

Edge: `python backtest.py` räknar förväntat värde per rad från Svenska Spels startodds, folkets streck och utdelningen (sedan 2022), och jämför med faktiska träffar per vinstnivå. Tar ~10 min.

Nästa omgång: `python nasta_rad.py --budget 100 --bankrulle 10000` föreslår värderader (sparas i `data/nasta_rader.txt`) och visar insats enligt Kelly. Kör nära spelstopp, eftersom folkets streck ändras under veckan.

Faktorer: `python faktorer.py` skattar en logistisk regression per tecken med folkets streck som utgångspunkt. Koefficienterna visar vilka parametrar folket felbedömer, och ett test på senare säsonger visar om de hjälper mot oddsen.

Nyheter: `python nyheter.py` använder oddsrörelsen under veckan (startodds till stängningsodds) som mått på skador och andra nyheter, och visar om folket tar in dem.

Fördelning: `python fordelning.py` jämför Poisson, negativ binomial, Dixon-Coles och Poisson med uppblåst kryss för matchresultaten, med förväntade mål från oddsen.

Egen modell: `python egen_modell.py` anpassar lagstyrkor och egna variabler (Poisson-regression med tidsviktning, COM-Poisson för resultat), vecka för vecka utan framtidsläckage, och testar mot oddsen på 24/25 och framåt.

Faktorer mot oddsen: `python mot_oddsen.py` (eller `AvgC` för stängningsodds) testar vilka faktorer oddsen underskattar, med oddsen som utgångspunkt.

Utvärdering: `python utvardering.py` spelar strategin omgång för omgång utan framtidsläckage och jämför modellens förväntade värde med vad raderna faktiskt hade gett, per vinstnivå.

Experttips: `python experter.py` rättar tipsmedoss tecken per match mot oddsen och skattar vilken vikt de ska få i en blandning (i praktiken ingen).
