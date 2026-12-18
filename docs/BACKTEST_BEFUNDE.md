# Backtest-Befunde — 24.08.2026

Vermessung der Confluence-Strategie unter realistischen Bedingungen, nachdem die
bisherige Kalibrierung (68 % Trefferquote, 30-Tage-Fenster) mit zu günstigen
Annahmen gerechnet hatte.

## Kurzfassung

**Die Strategie ist unter realen Gebühren über drei unabhängige Zeiträume
verlustbringend.** Kein echtes Kapital auf dieser Basis.

Die Umkehr des Risiko/Ertrag-Verhältnisses (TP größer als SL) verbessert das
Ergebnis erheblich — von summiert −55,5 % auf −19,1 % — reicht aber nicht bis in
den positiven Bereich. Das verbleibende Problem ist die Signalqualität, nicht
mehr das Money Management.

## Was die Annahmen verzerrt hatte

| Annahme bisher | Realität |
|---|---|
| Taker-Gebühr 0,06 % | Bitpanda Fusion Stufe 1: **0,25 %** (Round-Trip 0,50 %) |
| Shorts möglich | Fusion ist Spot: *„Short selling is not supported by this API"* |
| Hebel 6× | Kein Leverage-Feld in der Fusion-Order-API |
| Startkapital 10.000 € im Harness | Reales Konto: 100 € |
| Mindestordergröße egal | Fusion: **25 €** je Order (BTC-EUR, gemessen über `/v1/pairs` → `minOrderAmount` am 24.08.2026; kann je Paar und über die Zeit abweichen — der Bot liest den Wert seit Okt. 2026 bei jedem Start neu) |
| 200-EMA-Trendfilter | Live nur 99er-EMA — `.tail(100)` kappte die Historie |

## Der Kern: das Risiko/Ertrag-Verhältnis

Die Konfiguration fuhr `tp_atr_multiplier: 5` und `sl_atr_multiplier: 7` — der
Stop lag **weiter weg als das Ziel**. Das treibt die Trefferquote nach oben, macht
aber jeden Verlust 1,4-mal so schwer wie jeden Gewinn.

Bei typischen 0,3 % ATR (Gewinn 1,5 %, Verlust 2,1 %) und 0,5 % Round-Trip-Kosten:

    nötige Trefferquote = (2,1 + 0,5) / (1,5 + 2,1) = 72 %

Real erreicht wurden 55–65 %. Das erklärt, warum Konfigurationen mit 64 %
Trefferquote trotzdem −27,9 % lieferten.

## Messreihe: TP/SL-Profile über drei Marktphasen

Jeweils bester Return aus 48 Kombinationen, Taker 0,25 %, 90-Tage-Fenster:

| Profil | Mai–Aug 2026 | Feb–Mai 2026 | Nov 2025–Feb 2026 | Summe |
|---|---|---|---|---|
| TP 5 / SL 7 (bisherige Config) | +2,8 % | −27,9 % | −30,4 % | **−55,5 %** |
| **TP 12 / SL 5** (robustester) | +7,4 % | −19,3 % | −7,2 % | **−19,1 %** |
| TP 16 / SL 6 | +14,1 % | −25,2 % | −14,6 % | −25,7 % |
| Buy & Hold (Ø 3 Coins) | +12,2 % | +8,5 % | −28,0 % | — |

`16:6` gewinnt im ersten Fenster, verliert aber in den anderen stärker. Es
auszuwählen wäre derselbe Fehler wie die ursprüngliche 30-Tage-Kalibrierung.

Bei 12:5 liegt die nötige Trefferquote bei ~41 %. Erreicht: 40,2 % (Fenster 1,
knapp positiv), je ~35 % (Fenster 2 und 3, negativ). Die Lücke ist der Verlust.

## Overfitting-Nachweis

Die optimale Schwelle wandert je Zeitraum erheblich:

| Fenster | optimale Schwelle |
|---|---|
| 30 Tage (ursprüngliche Kalibrierung) | 0,646 |
| Mai–Aug 2026 | 0,827 |
| Feb–Mai 2026 | 0,857 |
| Nov 2025–Feb 2026 | 0,868 |

Die Config fährt 0,647. Ein Parameter, der je nach Fenster um 30 % springt, ist an
ein Fenster angepasst, nicht kalibriert.

## Wo der Bot tatsächlich Wert hat

Im Abwärtsfenster (Nov 2025–Feb 2026) hielt er mit 12:5 den Verlust bei −7,2 %,
während Halten −28 % kostete: gut **20 Punkte Vorsprung**. Als defensives
Instrument funktioniert er, als Renditequelle bislang nicht.

## Der Trend-Faktor war tot

`multi_timeframe_trend` rechnete `score = min(spread * 8, 1.0)`. Für Score 1,0
hätte es 12,5 % EMA-Spread gebraucht; real kommen auf 5m-Kerzen höchstens 0,83 %
vor (gemessen über 1971 Kerzen BTC/ETH/SOL-EUR). Der Faktor erreichte nie mehr als
**0,066** und senkte als toter Ballast den Mittelwert aller Technik-Faktoren.

Jetzt ATR-normalisiert (`spread / atr_pct`), Median 0,483 statt 0,008. Die
Backtest-Performance verbessert das allerdings **nicht** — der Faktor ist nur
nicht mehr kaputt.

## Faktor-Analyse (25.08.2026): es fehlt das Signal, nicht die Kalibrierung

Gemessen mit `tools/factor_analysis.py`: Für jedes Signal wird der reine Ausgang
bestimmt (läuft der Kurs zuerst ins TP oder ins SL, ohne Portfolio-Effekte), dann
je Faktor die Rangkorrelation zwischen Score und Ausgang — der Information
Coefficient. Über dieselben drei 90-Tage-Fenster, je ~46.000 auswertbare Signale.

### Einzelfaktoren: keiner ist über Marktphasen stabil

| Faktor | Mai–Aug | Feb–Mai | Nov–Feb | stabil? |
|---|---|---|---|---|
| multi_timeframe_trend | −0,053 | −0,004 | −0,008 | nein |
| momentum | −0,023 | +0,003 | −0,001 | nein |
| sentiment | +0,022 | +0,032 | **−0,063** | Vorzeichen dreht |
| mean_reversion | +0,021 | +0,010 | +0,008 | ja, aber ≈ 0 |
| volatility_filter | −0,012 | −0,052 | −0,042 | nein |
| volume_confirmation | −0,002 | −0,004 | +0,022 | nein |
| macro_news_filter | konstant | konstant | konstant | reiner Ballast |

Wechselnde Vorzeichen zwischen Marktphasen heißt: kein Signal, sondern
angepasstes Rauschen.

### Der Gesamtscore hat ebenfalls keine Vorhersagekraft

| Fenster | IC | Trefferquote Q1→Q5 |
|---|---|---|
| Mai–Aug 2026 | −0,009 | 27 % 26 % 26 % 25 % 26 % |
| Feb–Mai 2026 | +0,016 | 29 % 25 % 29 % 30 % 29 % |
| Nov 2025–Feb 2026 | **−0,055** | 29 % 29 % 24 % 24 % 23 % |

In zwei Fenstern ist die Trefferquote über alle Quintile praktisch identisch, im
dritten fällt sie monoton. **`min_confluence_score` filtert damit nicht nach
Qualität, sondern nur nach Menge** — die gesamte Kalibrierhistorie an dieser
Schwelle (0,66 → 0,647 → Perzentil-Sweeps) optimierte einen Parameter, der nichts
sortiert.

### Größenordnung

Trefferquote über alle Signale: 30,6 % / 28,6 % / 25,7 %. Nötig bei TP 12× / SL 5×
sind ~39 %. Für die fehlenden ~10 Punkte bräuchte es einen IC um 0,15; vorhanden
sind 0,01–0,06 mit wechselndem Vorzeichen. Das ist keine Lücke, die Gewichtung,
Schwellen oder das Aussortieren einzelner Faktoren schließen können.

**Konsequenz: Nicht weiter an Gewichten, Schwellen oder TP/SL drehen.** Die sieben
Faktoren sind OHLCV-Ableitungen auf 5m-Kerzen plus ein täglicher Stimmungsindex —
auf diesem Zeitraster ist kein verwertbarer Vorsprung in den Daten.

### Methodischer Merkposten

Ein erster Lauf über nur 10 Tage zeigte scheinbar starke Werte (sentiment
IC −0,375, volatility_filter +0,260). Beides war ein Artefakt: Langsam variierende
Faktoren — Fear & Greed liefert einen Wert pro Tag — haben über kurze Strecken zu
wenige Ausprägungen, die Quintile trennen dann nach Kalendertagen statt nach
Signalstärke. Erkennbar am nicht-monotonen Verlauf (Einbruch im obersten
Quintil). Faktor-Analysen deshalb nie unter 90 Tagen.

## Zeitrahmen 1h statt 5m (Schritt 2 des Datenquellen-Plans): negativ

Dieselben Faktoren, dieselben drei Fenster, 1h-Kerzen, Horizont 120 Bars = 5 Tage:

| Fenster | Trefferquote 5m | Trefferquote 1h |
|---|---|---|
| Mai–Aug 2026 | 30,6 % | **19,3 %** |
| Feb–Mai 2026 | 28,6 % | **20,3 %** |
| Nov 2025–Feb 2026 | 25,7 % | **33,8 %** |

In zwei von drei Fenstern deutlich schlechter. Die ICs sind betragsmäßig größer
(bis ±0,14), wechseln aber weiter die Vorzeichen, und die Quintil-Verläufe werden
erratisch — bei ~2.400 statt 46.000 Signalen ist das grösstenteils Rauschen.
**Der Zeitrahmen ist nicht die Ursache.**

## Null-Modell: der Vorsprung gegenüber Zufall

`tools/null_model.py` vergleicht dieselben Kerzen, TP/SL-Regeln, Horizonte und
die ATR-Verteilung — nur Einstiegszeitpunkt und Richtung werden gewürfelt.

| Fenster | Confluence | Zufall | Differenz | |
|---|---|---|---|---|
| Mai–Aug 2026 | 26,1 % | 25,6 % | +0,6 % (1,9 σ) | nicht unterscheidbar |
| Feb–Mai 2026 | 28,6 % | 26,9 % | +1,7 % (5,5 σ) | besser als Zufall |
| Nov 2025–Feb 2026 | 25,7 % | 26,8 % | −1,0 % (−3,4 σ) | schlechter als Zufall |

Im Mittel **+0,4 Prozentpunkte** gegenüber Münzwurf-Einstiegen. Der Vorsprung ist
im mittleren Fenster mit 5,5 Standardfehlern real, aber nicht stabil — im dritten
kehrt er sich signifikant um. Und er ist um eine Größenordnung zu klein: bis zum
Break-even fehlen ~11 Punkte, geliefert wird im besten Fall 1,7.

Auf beiden Zeitrastern landen die Trefferquoten also fast genau dort, wo ein
Zufallsprozess mit diesem Chance-Risiko-Verhältnis landet. Merke: Eine
Trefferquote ist ohne diesen Vergleich nicht interpretierbar — 30 % klingt
schlecht, 60 % gut; was zählt, ist der Abstand zum Zufall bei gleichem TP/SL.

## Funding Rate (Schritt 1 des Datenquellen-Plans): negativ

Getestet mit `tools/funding_factor_test.py`. These: Hohe positive Funding Rates
zeigen überhitzte Long-Positionierung und gehen Rücksetzern voraus — dann müsste
ein Long-Einstieg bei hoher Rate schlechter laufen, also ein negativer IC.

Methodik: Funding wird alle 8 h fixiert, über 90 Tage sind das 270 Werte je
Symbol. Ein Test pro 5m-Kerze hätte 45.000 stark autokorrelierte Beobachtungen
und viel zu optimistische p-Werte ergeben — deshalb genau **eine Beobachtung je
Funding-Periode**.

| Fenster | IC | p | Beobachtungen |
|---|---|---|---|
| Mai–Aug 2026 | +0,025 | 0,52 | 670 |
| Feb–Mai 2026 | −0,042 | 0,27 | 696 |
| Nov 2025–Feb 2026 | +0,021 | 0,59 | 635 |

Nichts davon ist signifikant, die Vorzeichen wechseln, kein Quintil-Gradient.

**Einschränkung, fairerweise:** Die Raten lagen durchgehend zwischen −0,009 % und
+0,010 % pro 8 h, also um den Binance-Normalwert. Extreme Positionierung, bei der
dieser Faktor erst aussagekräftig wird, kam in den 270 Tagen nicht vor. Der Test
schliesst nicht aus, dass Funding in einer Euphorie- oder Panikphase etwas taugt —
für den Alltagsbetrieb liefert es nichts. Mit ~670 Beobachtungen liessen sich zudem
nur Effekte ab etwa |IC| 0,08 nachweisen; ein kleinerer echter Effekt wäre
untergegangen, würde aber ohnehin nicht reichen (nötig wären ~0,15).

## Abbruchkriterium erreicht (26.08.2026)

Der Plan legte vorab fest: Zeigt nach Schritt 1 und 2 kein Faktor über drei
Fenster einen stabilen IC ≥ 0,03, ist die Strategie-Idee auf diesem Zeitraster
erschöpft. Schritt 2 (Zeitrahmen 1h): negativ. Schritt 1 (Funding Rate): negativ.

**Konsequenz: keine weitere Optimierung an Gewichten, Schwellen, TP/SL oder
weiteren Faktoren aus Kerzendaten.** Offen bleibt allein Schritt 0 — Orderbuch-
und Orderflow-Daten selbst sammeln, weil sie historisch nicht beschaffbar sind
und als einzige Quelle noch ungeprüft ist.

## Regime-Erkennung (06.10.2026): misst nicht, was sie behauptet

Der Bot meldete praktisch immer `low_vol_chop`. Über 30 Tage BTC/ETH/SOL-EUR auf
5m: 91–94 % `low_vol_chop`, Rest `ranging`, **nie** `trending` oder
`high_vol_event`. Zwei Rechenfehler in `RegimeDetector`:

1. `short_vol = std(12 Renditen) · √12` ist eine Stunden-Vola (Median 0,3–0,5 %,
   Maximum 1,9–3,6 %). Die Schwellen 0,16 und 0,85 liegen 45–60× darüber — die
   Bedingung für „ruhig“ ist immer wahr, „hohe Volatilität“ unerreichbar.
2. `vol_ratio = (std12 · √12) / (std30 · √30)` enthält den Faktor √(12/30) = 0,63.
   Bei gleicher Schwankung ergibt sich 0,63 < 0,85 → „ruhig“.

Folgen: Gewichte stehen immer im chop-Profil, das Sentiment deutet Gier als
**Short**-Signal (auf Spot verworfen), `volatility_level < 0.2` ist immer wahr.

Korrekte Messung (`MarketConditions`: Schwankung relativ zum eigenen Fenster,
Kaufman-Effizienz, Schwellen aus 90-Tage-Perzentilen) ergibt ~70 % Spanne,
16–20 % ruhig, 7 % Trend, 4–6 % hohe Volatilität. **Im Handel getestet war sie
schlechter** — real: 0,25 %, nur Long, 12:5, 30 € Mindestorder, 100 € Kapital,
Schwelle 0,647, Cooldown 6 Kerzen:

| 90-Tage-Fenster bis | alte Erkennung | korrekte Erkennung | Buy & Hold |
|---|---|---|---|
| 20.02.2026 | −65,7 % | −80,6 % | −28,0 % |
| 20.05.2026 | −43,7 % | −71,2 % | +8,5 % |
| 20.08.2026 | −43,5 % | −72,7 % | +0,3 % |
| 06.10.2026 | +5,7 % | −47,0 % | +48,0 % |

Die Strategie ist auf das falsche Etikett eingestellt; die Profile für Trend und
hohe Volatilität waren toter Code und nie kalibriert. **Entscheidung:** Handel
weiter mit `RegimeDetector`, `MarketConditions` nur im Dashboard.

Zweiter Befund aus derselben Messreihe: Mit **100 €** Kapital und 30 €
Mindestorder (jede Position ~30 % des Kapitals) verliert die Live-Konfiguration
44–66 % in drei von vier Fenstern. Die milderen Zahlen oben (−7 bis −19 % bei
12:5) galten für 10.000 € Kapital. Trefferquote 28–35 %, nötig ~41 %.

> **Korrektur 12.10.2026:** Diese Messreihe lief mit dem Signal-Hebel (~6×),
> nicht mit dem Hebel 1 des Spot-Betriebs — siehe nächster Abschnitt. Die
> Beträge sind dadurch etwa doppelt so groß; die Rangfolge alt/neu bleibt.

## Shorts und Perpetuals (12.10.2026): die Gebühr zählt, nicht die Short-Seite

Frage: Würde der Bot mit Shorts (über Perpetual Futures) besser abschneiden?
Gemessen in denselben vier 90-Tage-Fenstern, 100 € Kapital, 30 € Mindestorder,
TP/SL 12:5, Floor `min_tp_pct` 0,8 %, Verlust-Sperre 6 Kerzen.

**Werkzeug-Fehler vorab:** `tools/backtest_confluence.py` nahm bisher immer den
Hebel aus dem Signal (`base_leverage: 6` → ~4–7×), auch mit `LONG_ONLY=1`. Live
handelt der Bot im Spot-Modus mit 1×. Alle Spot-Zahlen vor dem 12.10. sind
deshalb etwa doppelt so schlecht wie die Wirklichkeit (Zeile „Signal-Hebel“
unten). Neu: `LEVERAGE=1` erzwingt den Hebel.

Annahmen für Perps: 0,05 % Taker, Funding 0,01 % je 8 h (Longs zahlen, Shorts
bekommen) — Werte aus `docs/KRYPTO_BOTS_IM_VERGLEICH.md`, nicht an einer
konkreten Börse geprüft.

Rendite je Fenster bei der Live-Schwelle 0,647:

| Variante | bis 20.02. | bis 20.05. | bis 20.08. | bis 12.10. |
|---|---|---|---|---|
| Buy & Hold | −28,0 % | +8,5 % | +0,3 % | +31,2 % |
| **Spot nur Long, 0,25 %, 1× (live)** | −31,9 % | −24,7 % | −26,3 % | −13,9 % |
| Spot Long + Short, 0,25 %, 1× (gibt es nicht) | −24,4 % | −29,3 % | −27,8 % | −14,6 % |
| Perp nur Long, 0,05 %, 1× | −14,2 % | −3,1 % | −6,6 % | +8,0 % |
| Perp Long + Short, 0,05 %, 1× | −4,6 % | −1,9 % | −1,8 % | +2,5 % |
| Perp Long + Short, 0,05 %, 2× | −7,8 % | −4,1 % | −3,9 % | +2,4 % |
| Spot nur Long, Signal-Hebel (alte Rechnung) | −68,3 % | −43,9 % | −44,6 % | −12,1 % |

Ergebnis der Short-Trades allein (Perp, 1×): +7,7 / −2,4 / +2,6 / −5,3 € —
summiert **+2,6 € über 360 Tage**. Mit Spot-Gebühren −43,5 €.

- **Die Gebühr ist der größte Hebel:** 0,25 % → 0,05 % bringt 10–22
  Prozentpunkte je Fenster. Bei 0,25 % kostet ein Fenster 24–29 € Gebühren auf
  100 € Kapital.
- **Shorts glätten, bringen aber keinen Ertrag:** Gewinn im Bärenfenster, Verlust
  im Bullenfenster. Passt zur Literatur (Short-Seite in Krypto-Trendfolge schwach).
- **Hebel 2× ist schlechter als 1×.**
- Keine Variante schlägt Buy & Hold über alle Fenster (summiert −5,8 % gegen +12 %).

Nicht belastbar: Bei Schwelle 0,85 sah Long + Short besser aus (+13,7 / −7,7 /
+6,7 / −1,0 %). Das ist eine von 18 gerechneten Varianten, nachträglich
gewählt — kein Beleg. **Entscheidung:** kein Konto für Shorts eröffnen; der Bot
bleibt Spot-only.

## Tageskerzen-Trendfilter (12.10.2026): der erste Ansatz mit positivem Ergebnis

Test T1 aus `docs/KRYPTO_BOTS_IM_VERGLEICH.md`, Werkzeug `tools/backtest_daily.py`.
Sechs vorab festgelegte Varianten, alle berichtet: Halten (je Coin gleicher
Anteil), Trendfilter (halten, solange Schlusskurs > gleitender Durchschnitt 50 /
100 / 200 Tage), Momentum (halten, solange die Coin über 30 / 90 Tage gestiegen
ist). Entscheidung am Tagesschluss, Ausführung zum Eröffnungskurs des
Folgetags, 0,25 % je Order, Mindestorder 30 € mit Anhebung wie live.

Gesamtrendite (größter Rückgang in Klammern):

| Variante | BTC+ETH+SOL ab 02/2021, 100 € | BTC ab 03/2018, 100 € | BTC+ETH ab 03/2018, 1000 € |
|---|---|---|---|
| Halten | +299 % (92 %) | +629 % (77 %) | +414 % (81 %) |
| SMA 50 | +1147 % (56 %) | +1857 % (59 %) | +2424 % (58 %) |
| SMA 100 | +380 % (64 %) | +1797 % (39 %) | +1386 % (60 %) |
| SMA 200 | +1483 % (50 %) | +615 % (65 %) | +977 % (64 %) |
| Momentum 30 | +1307 % (43 %) | +748 % (66 %) | +1907 % (58 %) |
| Momentum 90 | +358 % (64 %) | +647 % (67 %) | +516 % (72 %) |

In den vier 90-Tage-Fenstern des Confluence-Backtests (BTC/ETH/SOL): SMA 100
−1 / −7 / +10 / +32 %, SMA 200 ±0 / ±0 / +4 / +21 % gegen Confluence live
−32 / −25 / −26 / −14 %.

- **Der Wert ist Crash-Schutz:** 2022 verlor Halten 65–76 %, die Trendfilter
  9–40 %; 2018 ähnlich.
- Risikobereinigt (Sharpe 0,8–1,2 gegen 0,6–0,7) fast überall besser als Halten;
  nur bei BTC allein liegen SMA 200 und Momentum etwa gleichauf.
- **Keine Variante ist überall die beste** — robust ist die Kombination mehrerer
  Rückblick-Längen, nicht die Auswahl der besten.
- 15–85 Trades pro Jahr statt ~190 in 90 Tagen; die Gebühr verliert ihr Gewicht.
- **100-€-Falle:** BTC+ETH mit 100 € friert nach 2018 ein — unter 60 € Kapital
  ist eine 30-€-Order mehr als die Hälfte, die meisten Varianten kaufen nie
  wieder (Endstand ~−42 %). Mit 1000 € tritt das nicht auf.
- Vorbehalte: USDT- statt EUR-Kurse, kein Slippage, keine Steuer; SOL ist im
  Nachhinein gewählt (Gegenprobe ohne SOL bestätigt das Bild).

### Mehrheitsregel und Live-Größe (14.10.2026)

Nachträglich ergänzt, darum ausdrücklich als solche markiert: **vote3** hält
eine Coin, solange mindestens 3 der 5 Regeln oben halten wollen. Gewählt, weil
keine Einzelregel überall die beste war — nicht, weil vote3 irgendwo gewann.
1000 € Start, 0,25 %:

| Korb | je Coin | Halten | vote3 | größter Rückgang Halten → vote3 |
|---|---|---|---|---|
| BTC+ETH+SOL ab 02/2021 | ⅓ | +286 % | +502 % | 92 → 59 % |
| BTC ab 03/2018 | alles | +624 % | +1311 % | 77 → 47 % |
| BTC+ETH ab 03/2018 | ½ | +409 % | +1752 % | 81 → 54 % |
| BTC+ETH+SOL ab 02/2021 | **20 %** | +172 % | +313 % | 85 → 47 % |
| BTC+ETH ab 03/2018 | **20 %** | +163 % | +439 % | 61 → 37 % |

vote3 ist nie die beste und nie die schlechteste Einzelregel, schlägt Halten
aber überall. 2022: −13 bis −37 % statt −27 bis −76 %.

**20 % je Coin** ist die Live-Größe: Der RiskManager begrenzt jede Position
hart auf 20 % des Kapitals, höchstens 60 % sind investiert. Nicht simuliert:
das Tageslimit (10 % Verlust an einem Tag → alles schließen) — bei 60 %
Investitionsgrad bräuchte es dafür einen Tagesrutsch aller Coins um ~17 %.

Live läuft vote3 als zweiter Paper-Bot (`strategies/daily_trend.py`,
Container `trading-trend`, Overlay `config/daily_trend.yaml`). Der Backtest
lädt die Regeln aus derselben Datei. Unterschiede zum Backtest: Kraken-EUR-
Tageskerzen statt Binance-USDT, Ausführung zum Fusion-Kurs beim nächsten
Abgleich (alle 15 min) statt exakt zum Tageseröffnungskurs.

## Donchian-Ausbruch für Panda-9 (28.10.2026)

Anlass: Panda-9 (Confluence) lag live vom 11. bis 28.10. bei 16 Trades, einem
Gewinner und −6,6 %, wie von der Faktor-Analyse vorhergesagt. Statt weiter am
Score zu drehen, bekommt der 100-€-Bot eine zweite Trendfamilie, damit die
beiden Paper-Bots Verschiedenes testen: **Donchian-Ausbruch** auf Tageskerzen,
Kauf über dem Hoch der vorigen N Tage, Verkauf unter dem Tief der vorigen M
Tage. Vor dem Lauf festgelegt: don20 = 20/10 (Turtle-System 1), don55 = 55/20
(System 2); dazu `MAX_POSITIONS` im Backtest (wollen mehr Coins rein, gewinnt
die Reihenfolge BTC → ETH → SOL).

100 € Start, 0,25 %, je Coin 20 % (wie live auf die 30-€-Mindestorder
angehoben), Gesamtrendite (größter Rückgang):

| Korb, höchstens | Halten | vote3 | don20 | don55 |
|---|---|---|---|---|
| BTC+ETH+SOL ab 02/2021, 1 | +23 % (30 %) | +157 % (36 %) | +98 % (22 %) | +55 % (31 %) |
| BTC+ETH+SOL ab 02/2021, **2** | +41 % (60 %) | +190 % (49 %) | **+107 % (28 %)** | +97 % (39 %) |
| BTC+ETH+SOL ab 02/2021, 3 | +241 % (91 %) | +377 % (48 %) | +221 % (38 %) | +292 % (38 %) |
| BTC+ETH ab 07/2018, 1 | +300 % (61 %) | +211 % (32 %) | +179 % (16 %) | +87 % (34 %) |
| BTC+ETH ab 07/2018, 2 | +427 % (72 %) | +594 % (37 %) | +335 % (22 %) | +318 % (39 %) |

- **Positiv in jeder Variante**, mit dem kleinsten Rückgang aller Regeln
  (don20 16–38 %). 2022: −9 bis −33 % statt bis −68 % beim Halten.
- **Nicht besser als vote3:** Die Mehrheitsregel bringt fast überall mehr
  Rendite; don20 ist die vorsichtigere Variante, nicht die stärkere. In den
  letzten 90-Tage-Fenstern liegt don20 sogar meist hinter vote3
  (z. B. −8,5 / −9,1 / +2,5 / +4,9 % gegen −0,9 / −5,0 / +9,6 / +15,9 %).
- 2025 und 2026 bisher leicht negativ (−5 bis −10 %) — Seitwärtsmärkte sind
  für Ausbruchsregeln das schlechteste Umfeld.
- Mit 1 Position steckt bei 100 € nur die 30-€-Mindestorder im Markt; die
  Equity bewegt sich dann kaum. Darum live **2 Positionen**
  (`max_concurrent_positions` bleibt 2).
- Gewählt wurde don20 (bessere Sharpe und kleinerer Rückgang als don55 in
  allen fünf Läufen) — nachträglich zwischen zwei vorab festgelegten Varianten,
  also kein Beleg, dass 20/10 die richtige Länge ist.

Live: `strategies/daily_trend.py` mit `rule: donchian` (settings.yaml), selber
Abgleich-Loop wie Trend-1, dieselbe Funktion `donchian_hold` im Backtest. Weil
der Zustand vom Verlauf abhängt, kauft der Bot nach einem Neustart auch einen
Ausbruch, der schon Tage zurückliegt — im Backtest wäre er dort schon drin.
Neustart am 28.10. mit 100 €, alte Datenbank gesichert.

## Long/Short auf 4h-Kerzen (24.11.2026): Swing-1

Wunsch: ein dritter Paper-Bot, der mehr handelt und so tut, als könnte er
shorten. Werkzeug `tools/backtest_longshort.py`, sechs Varianten vorab
festgelegt und alle berichtet; BTC/ETH/SOL/XRP (Binance USDT), 20 % je Coin,
0,25 % je Seite, Hebel 1, Ausführung zur nächsten Eröffnung, **keine Leihkosten**.

| Variante | Trades/Monat | letzte 365 T | letzte 90 T | ab 03/2021 |
|---|---|---|---|---|
| 1d Donchian 20/10 Long/Short | ~7 | −1 % (Rückgang 33 %) | ±0 % | −14 % |
| **4h EMA 20/50, immer drin** | ~14 | **−11 %** (37 %) | **+5 %** | +20 % |
| 4h Donchian 55/20 Long/Short | ~17 | −6 % | −8 % | −41 % |
| 4h Donchian 20/10 Long/Short | ~35 | −34 % | −23 % | −71 % |
| 1h EMA 20/50, immer drin | ~58 | −54 % | −24 % | −77 % |
| Halten | – | −36 % (41 %) | −25 % | +114 % |

- **Mehr Trades = schlechter.** Ab ~30 Trades im Monat fressen 0,25 % Gebühr alles.
- **Short federt den Abwärtsmarkt ab**, verdient im letzten Jahr aber nichts.
- **Die Spalte „ab 2021" ist wertlos:** kein Rebalancing, SOL dominiert. Ein Start
  zwei Monate früher (01/2021) ergab für die EMA-Variante +474 % statt +20 %.
- Werkzeug-Fehler unterwegs: `parse8601('2021-01-01')` liefert ohne Uhrzeit
  `None` → ccxt lud nur die letzten 1000 Kerzen. Das Werkzeug nutzt jetzt die volle Angabe.

**Entscheidung (Nici, 24.11.2026):** 4h EMA 20/50 läuft als **Swing-1**
(`config/ema_4h.yaml`, `spot_only: false` nur dort) mit 1000 €. Gleichzeitig
startet Panda-9 mit 1000 € statt 100 €, damit alle drei Bots direkt vergleichbar sind.
Das ist ein Vergleichsexperiment, kein Echtgeld-Kandidat: Fusion kann nicht shorten.

## Nächste Schritte, falls weiterverfolgt

1. **Andere Datenquellen.** Der Bot sieht nur Kerzen. Orderbuchtiefe und
   -ungleichgewicht, Funding Rates, Open Interest, Liquidationen bleiben
   ungenutzt — daher kommen kurzfristige Krypto-Signale üblicherweise. Der
   Fusion-Feed liefert bereits Orderbuchdaten.
2. **Größerer Zeitrahmen.** 5m ist für Kerzen-Indikatoren stark verrauscht; auf
   1h/1d ist mehr Struktur vorhanden, und die Gebühr fällt seltener an.
3. **Jeden neuen Faktor zuerst durch `tools/factor_analysis.py` schicken.** Ein
   IC unter 0,03 oder ein Vorzeichenwechsel zwischen Fenstern heißt: nicht
   einbauen. Das kostet Minuten statt Wochen Papierbetrieb.
4. Erst wenn ein Profil über alle Fenster positiv ist, über Kapitaleinsatz reden.

## Werkzeug

`tools/backtest_confluence.py` ist jetzt über die Umgebung steuerbar:

    TAKER_FEE=0.0025      # echte Börsengebühr
    DAYS=90               # Fensterlänge
    BACKTEST_END=2026-05-20   # Fensterende (leer = bis jetzt)
    TPSL="12:5,16:6"      # TP/SL als ATR-Vielfache
    LONG_ONLY=1           # Spot-Börse ohne Shorts
    MIN_ORDER_AMOUNT=30   # Mindestordergröße der Börse (Fusion: 30 €); wie live
                          # angehoben, solange ≤ 50 % des Kapitals
    THRESHOLDS=0.647      # feste Schwellen zusätzlich zu den Perzentilen
    MIN_TP_PCT=0.010      # TP-Floor über den Round-Trip-Kosten
    START_CAPITAL=100     # reales Kapital statt 10.000
    GRID_CACHE=1 GRID_CACHE_PATH=/tmp/grid_w1.pkl   # Pass 1 überspringen
    LEVERAGE=1            # fester Hebel (Spot live: 1); ohne Angabe Signal-Hebel ~6x
    FUNDING_8H=0.0001     # Perp-Funding je 8 h; Longs zahlen, Shorts bekommen

Je Lauf stehen im JSON-Ergebnis zusätzlich `long_pnl`, `short_pnl`,
`short_wins` und `fees` (Summe der Gebühren).

## Unabhängige Prüfung (17.11.2026): Tagestrend gegen Zufall und außerhalb der Stichprobe

Werkzeug: `tools/robustness_daily.py` (gleicher Simulator wie `backtest_daily.py`).
Daten: Binance-Tageskerzen bis 16.11.2026, 0,25 % je Order, Mindestorder 30 €.

**Die +107 % für don20 sind reproduzierbar** (BTC+ETH+SOL ab 02/2021, 100 €,
je Coin 20 %, höchstens 2 Positionen: +107,2 %, Rückgang 27,8 %, 82 Rundreisen,
15,87 € Gebühren). Halten liegt bis heute bei +19,5 % statt der oben genannten
+41 % — der Markt ist seit Ende Oktober gefallen.

### Zufalls-Baseline

Je Coin dieselben Halte- und Pausenphasen (gleiche Zahl Trades, gleiche Zeit im
Markt), nur in zufälliger Reihenfolge. Anteil der Zufallsläufe, die mindestens
so gut sind wie die Regel:

| Lauf | Regel | Zufall Median (5–95 %) | Rendite | Sharpe | Rückgang |
|---|---|---|---|---|---|
| don20, 3 Coins ab 02/2021, 100 €, max. 2 (**Panda-9**) | +107 % | +77 % (−43 bis +245 %) | **33 %** | 35 % | 6,5 % |
| don20, BTC+ETH ab 03/2018, 100 €, max. 2 | +328 % | +97 % (−46 bis +247 %) | 0,7 % | 3 % | 7,5 % |
| don20, 3 Coins **EUR** ab 12/2021, 100 €, max. 2 | +35 % | −20 % (−54 bis +90 %) | 32 % | 30 % | 6 % |
| vote3, 3 Coins ab 02/2021, 1000 €, max. 3 (**Trend-1**) | +279 % | +60 % (−22 bis +229 %) | 3,5 % | 10 % | 57 % |

In der Konfiguration, die Panda-9 tatsächlich fährt, ist die Rendite **nicht von
Zufalls-Timing unterscheidbar** — ein Drittel der Würfelläufe ist gleich gut
oder besser. Belegbar ist am ehesten der kleinere Rückgang (6–8 %), und das
gute Ergebnis ab 2018 stammt aus den Jahren vor 2023.

### Zeit-Split und Walk-forward

| | 1. Hälfte | 2. Hälfte (ab 01/2024 bzw. 07/2022) |
|---|---|---|
| don20, 3 Coins ab 02/2021 | +130 % (Sharpe 1,13) | **−9 %** (Sharpe −0,02) |
| Halten, gleiche Größe | +14 % | +9 % |
| don20, BTC+ETH ab 03/2018 | +318 % (Sharpe 1,28) | +9 % (Sharpe 0,20) |
| Halten, gleiche Größe | +31 % | +87 % |
| vote3, 3 Coins, 1000 € | +179 % | +25 % (Halten +2 %) |

Je Kalenderjahr (3 Coins, jedes Jahr frisch 100 €): don20 2024 +3 % (Halten
+46 %), 2025 −5 % (−6 %), 2026 −10 % (−20 %).

Walk-forward (Einstiegslänge N aus 5–100 auf den 730 Tagen davor nach Sharpe
gewählt, 365 Tage gehandelt, verkettet): 3 Coins ab 02/2023 gewählt +48 %,
fest 20 +57 %, Halten +57 %. BTC+ETH ab 03/2020: gewählt +108 %, fest 20
+305 %, Halten +490 %. **Die Auswahl der Länge auf Vergangenheitsdaten bringt
nichts** — die gewählte Länge springt (5, 30, 20, 15, 100, 10, 40).

Parameterfläche (3 Coins): N=10 +204 %, 15 +165 %, **20 +107 %**, 30 +126 %,
40 +91 %, 55 +64 %, 80 +238 %, 100 +242 %. Kein Plateau, aber überall positiv
und überall kleinerer Rückgang als Halten (26–54 % gegen 60 %).

Rollierende 2-Jahres-Läufe (Start jeden Monat, überlappend): don20 schlägt
Halten in **42 %** der Fälle (beide Körbe); negativ in 31 % (3 Coins, Halten
38 %) bzw. 14 % (BTC+ETH, Halten 28 %).

### Was das heißt

- **Belegt:** Die Regel halbiert etwa den größten Rückgang. **Nicht belegt:**
  dass sie mehr Rendite bringt als Halten oder als zufälliges Ein- und
  Aussteigen mit gleicher Marktzeit. Seit 2024 hat sie nichts verdient.
- **100 € schmeicheln dem Backtest:** Mit 100 € ist jede Position 30 € = 30 %
  des Kapitals (Mindestorder), mit 1000 € sind es 20 %. Derselbe Lauf mit
  1000 € bringt +80 % statt +107 %. Der Unterschied ist Positionsgröße über
  der 20-%-Grenze, kein Signalvorteil.
- **Kosten sind hier kein Problem:** 82 Rundreisen in 5,7 Jahren. Selbst 1 %
  je Seite lässt +67 % übrig (0 %: +122 %).
- **Signalquelle:** Live entscheidet auf Kraken-EUR-Kerzen, der Backtest auf
  Binance-USDT. Über 660 Tage unterscheidet sich der don20-Zustand an 70 (BTC),
  37 (ETH) und 34 (SOL) Tagen — 5–11 % der Zeit steht live etwas anderes als im
  Backtest. Gegen Binance-EUR sind es 19 / 6 / 16 Tage.
- **Tageslimit:** Im Backtest-Depot gab es einen Tag mit ≥10 % Verlust
  (−18,6 %). Live hätte der Risk-Loop dort alles verkauft; der Backtest bildet
  das nicht ab.
- **Nicht messbar von hier:** die echten Paper-Ergebnisse beider Bots
  (Datenbanken liegen nur auf dem VPS) und der echte Fusion-Spread.

### Alter Backtest (`backtest.py`)

Lauf am 17.11.2026, Binance 1h, 19.08.–17.11.2026, Hebel 10, mit Shorts:
Momentum −74,3 % (397 Trades, Sharpe −4,55), Mean Reversion −77,2 %, Breakout
+27,8 %, Scalper 0 Trades; Halten −5,3 %. Die in `momentum.py` genannten
„+4,2 %, Sharpe 1,14" lassen sich nicht nachstellen. Der Backtest rechnet eine
andere Regel als der Live-Pfad (Zustand statt Kreuzung, 1h statt 5m, Hebel 10
und Shorts statt Spot) — seine Zahlen sagen nichts über den Bot.

## Swing-2: kleine Swings mitnehmen (29.11.2026)

Anlass: Swing-1 hielt seit dem 24.11. vier Shorts (zusammen ≈ −5 € offen), während
alle vier Coins drei klare Swings von 3–9 % liefen (runter bis 25.11., hoch bis 27.11.,
runter bis 29.11.). **Im Nachhinein perfekt getroffen** wären das je Coin +15 bis
+24 % gewesen, bei 20 % je Coin ≈ +40 € — nur mit Wissen über die Zukunft.

Werkzeug `tools/backtest_swing.py`, acht schnellere Regeln vorab festgelegt, alle
berichtet; BTC/ETH/SOL/XRP (Binance USDT), 20 % je Coin, 0,25 % je Seite, Hebel 1:

| Regel | seit 24.11. | 90 T | 365 T | Trades/Monat |
|---|---|---|---|---|
| 4h EMA 20/50 (Swing-1) | −0,5 % | +3,8 % | −6,7 % | 14 |
| 4h EMA 9/21 | −4,1 % | −25,9 % | −50,8 % | 37 |
| 4h EMA 5/13 | −2,1 % | −20,7 % | −48,2 % | 56 |
| 1h EMA 9/21 | −1,5 % | −36,8 % | −67,9 % | 130 |
| 1h Zickzack, dreht nach 3 % | −1,3 % | −0,5 % | −47,0 % | 61 |
| 1h Zickzack, dreht nach 5 % | −5,5 % | −16,9 % | −27,1 % | 28 |
| 4h RSI 14, 30/70 gegen den Swing | −0,2 % | −18,5 % | −29,5 % | 6 |
| **1h RSI 14, 30/70 gegen den Swing** | **+0,1 %** | **+20,5 %** | **−6,7 %** | 25 |

Mit 0,1 % Gebühr: 1h RSI +27,4 % / +12,2 %, Swing-1 +5,8 % / +3,1 %.

- **Trendfolger schneller machen hilft nicht:** jeder Wechsel kostet 0,5 %, ein spät
  erkannter 3-%-Swing bleibt nach Gebühr fast bei null.
- **Nur die Gegen-Swing-Regel (1h RSI) fällt positiv auf** — aber als beste von acht,
  im Nachhinein ausgewählt. Darum kein Ersatz für Swing-1, sondern Vergleich live.

**Entscheidung (Nici, 29.11.2026):** 1h RSI 30/70 läuft als **Swing-2**
(`config/rsi_1h.yaml`, `rule: rsi`, `spot_only: false`) mit 1000 € neben Swing-1.

## Swing-Optimierung (04.12.2026) — VOR dem Rechnen festgelegt

Anlass: Stand 04.12. Swing-1 998,98 € (Shorts +60 € offen, vier Wechsel-Trades −61 €),
Swing-2 948,87 € (drei Gewinn-Trades, dann am 03.12. alles long in den Fall).

**Schritt 1, Live-Trades nachgerechnet:** Mit Kraken-EUR-Kerzen und denselben
Funktionen aus `strategies/daily_trend.py` entstehen exakt die Live-Wechsel
(Swing-1: SOL 01.12. 04:00 UTC long, 03.12. 12:00 short; XRP 01.12. 12:00 long,
03.12. 08:00 short. Swing-2: BTC 29.11. long, 01.12. 11:00 short, 03.12. 06:00 long;
SOL 29.11. short, 03.12. 06:00 long; ETH/XRP seit 29.11. long). Der Backtest bildet
den Live-Bot also richtig ab. Fehlerbilder:
- **Swing-1 sägt:** Richtung stimmte (Shorts im Plus), aber zwei kurze Kreuzungen
  drehten SOL und XRP für zwei Tage auf long — vier Verlust-Trades, zusammen −61 €.
- **Swing-2 fängt fallende Messer:** RSI < 30 im Abwärtstrend heißt „weiter runter",
  nicht „Boden". Ausstieg erst beim gegenteiligen Extrem (RSI > 70) gibt Gewinne zurück.

**Schritt 2, Varianten (fest, keine Parameter-Suche).** Jede zielt auf genau ein
Fehlerbild. Alle werden berichtet.

Swing-1 (Basis 4h EMA 20/50, immer drin):
| | Variante | gegen |
|---|---|---|
| A0 | Basis (live) | — |
| A1 | Puffer 1 %: dreht erst, wenn die EMAs > 1 % auseinanderliegen | Sägen |
| A2 | Puffer 0,5 × ATR 14 statt fester Prozent | Sägen |
| A3 | Bestätigung: neue Richtung muss 2 Kerzen halten | Sägen |
| A4 | Sperrzeit 24 h (6 Kerzen) nach jedem Wechsel | Sägen |
| A5 | Draußen im 1-%-Band statt Gegenrichtung | Sägen |
| A6 | Tagesfilter: nur handeln, wenn Tages-EMA 20/50 zustimmt, sonst draußen | Gegentrend |
| A7 | A1 + A6 | beides |

Swing-2 (Basis 1h RSI 14 30/70, gegen den Swing):
| | Variante | gegen |
|---|---|---|
| B0 | Basis (live) | — |
| B1 | Trendfilter: long nur bei 4h-EMA-20/50 long, short nur bei short; Gegenextrem → raus | fallendes Messer |
| B2 | Ziel RSI 50: long raus über 50, short raus unter 50 | Gewinn zurückgeben |
| B3 | Stop 2 × ATR 14 (Schlusskurs) ab Einstieg, danach draußen bis neues Signal | fallendes Messer |
| B4 | Zeit-Stopp 48 h, danach draußen bis neues Signal | Hängenbleiben |
| B5 | B1 + B2 | beides |

Einstiege bei B1–B5 erst beim *Kreuzen* der 30/70-Linie (sonst stiege B3/B4 nach
einem Stopp sofort wieder ein). B0 entspricht live (Zustand am Niveau).

**Testaufbau.** Abweichung vom Plan: Die letzten 90 Tage taugen nicht als
unberührte Prüfung — mit ihnen wurde am 29.11. Swing-2 ausgewählt. Darum:
- **Auswahl** auf den letzten 12 Monaten (01.12.2025 – 04.12.2026),
- **Prüfung** auf den zwei Jahren davor (01.12.2023 – 30.11.2025, Bullen- und
  Bärenphasen, für Swing-Regeln noch nie benutzt),
- **Live-Fenster** (ab 24.11. bzw. 29.11.) nur zur Information.
Binance-USDT-Kerzen, 20 % je Coin, Hebel 1, 0,25 % je Seite, Ausführung nächste
Eröffnung. **Neu: Leihkosten für Shorts** 0,02 % pro Tag (≈ 7 %/Jahr, Annahme;
zusätzlich mit 0,05 % pro Tag gegengerechnet).

**Kriterien für einen Sieger (alle müssen erfüllt sein):** in Auswahl UND Prüfung
nach Kosten vor der Basis; nicht mehr Trades pro Monat als die Basis; größter
Einbruch nicht tiefer als bei der Basis; Nachbarwerte (Puffer/Zeiten halb und
doppelt) ähnlich gut. Gibt es keinen, ist das das Ergebnis.

### Ergebnis (04.12.2026, `tools/backtest_swing_opt.py`)

Leihe 0,02 %/Tag; mit 0,05 %/Tag bleibt jede Reihenfolge gleich (Shorts kosten
dann 3–5 Punkte mehr). Rendite / größter Einbruch / Trades pro Monat:

| Variante | Prüfung 12/23–11/25 | Auswahl 12/25–12/26 | live ab 24.11. |
|---|---|---|---|
| A0 Basis 4h EMA 20/50 | −31,0 % / −51 % / 14,0 | −6,0 % / −38 % / 14,4 | +2,9 % |
| A1 Puffer 1 % | −40,5 % / −62 % / 7,1 | +17,5 % / −36 % / 5,7 | +7,3 % |
| A2 Puffer 0,5 ATR | −23,3 % / −52 % / 7,4 | +15,8 % / −34 % / 6,8 | +7,3 % |
| A3 Bestätigung 2 Kerzen | −26,5 % / −51 % / 13,2 | −0,7 % / −35 % / 13,1 | +1,4 % |
| A4 Sperrzeit 24 h | −30,5 % / −50 % / 13,3 | −4,5 % / −37 % / 14,2 | +2,8 % |
| A5 draußen im 1-%-Band | −28,7 % / −46 % / 24,6 | −8,2 % / −39 % / 23,3 | −1,2 % |
| A6 Tagesfilter | −10,8 % / −49 % / 16,2 | +8,6 % / −31 % / 16,1 | +5,1 % |
| A7 Puffer 1 % + Tagesfilter | −18,8 % / −55 % / 9,3 | +21,1 % / −31 % / 7,6 | +7,3 % |
| B0 Basis 1h RSI 30/70 | −67,7 % / −71 % / 20,2 | −17,3 % / −39 % / 24,7 | −5,2 % (live −5,1 %) |
| B1 Trendfilter 4h EMA | −53,8 % / −60 % / 20,0 | +7,8 % / −24 % / 24,6 | +1,3 % |
| B2 Ziel RSI 50 | −68,8 % / −69 % / 80,2 | −46,9 % / −50 % / 86,4 | −4,0 % |
| B3 Stop 2 ATR | −72,5 % / −73 % / 61,4 | −40,1 % / −46 % / 64,9 | −4,5 % |
| B4 Zeit-Stopp 48 h | −70,9 % / −71 % / 66,0 | −42,4 % / −50 % / 68,4 | −4,7 % |
| B5 Trendfilter + Ziel 50 | −43,1 % / −50 % / 37,8 | −18,8 % / −25 % / 39,9 | +0,2 % |
| Halten (nur long) | +114 % / −47 % | −39 % / −45 % | −8 % |

Nachbarwerte (`NEIGHBOURS=1`): Puffer+Tagesfilter 0,5 % −6,2 % / +16,7 % (DD −46/−30,
11,1 Tr), 2 % −8,7 % / +28,5 % (DD −49/−27, 6,4 Tr) — beide in allen Punkten vor der
Basis. Bestätigung 3 Kerzen −43 % in der Prüfung (A3 nicht robust). Trendfilter für
Swing-2 mit 4h EMA 9/21 −47 % / +32 %, mit Tages-EMA −45 % / +1,5 % — beide vor B0.

**Gegen die Kriterien:**
- **Swing-1: kein Sieger nach den festgelegten Regeln.** A3/A4 erfüllen alles knapp,
  aber die Nachbarn nicht (A3) bzw. nur ein Hauch Verbesserung (A4). A6 macht 2 Trades
  pro Monat mehr, A7 hat in der Prüfung 4 Punkte tieferen Einbruch. Die **Tagesfilter-
  Familie** (A6, A7, beide Nachbarn) ist der einzige Effekt, der in allen fünf Fassungen
  und beiden Zeiträumen deutlich vorne liegt (+12 bis +25 bzw. +15 bis +35 Punkte).
- **Swing-2: B1 (Trendfilter) erfüllt alle Kriterien**, Nachbarn auch. ABER: die Basis
  B0 verliert in der Prüfung **−68 %** — die Auswahl am 29.11. war Glück; B1 verliert
  dort immer noch −54 %. „Besser als sehr schlecht" ist nicht gut.
- **Engere Ausstiege (B2–B4) verschlimmern alles:** 3–4 × so viele Trades, Gebühren.
- **Alle Swing-Regeln verlieren in der Prüfung** (Bullenphase 2024/25), Halten +114 %.
  Long/Short-Swing auf 4 Coins hat über zwei Jahre nirgends Geld verdient.
- Live-Check: B0 im Backtest −5,2 %, live −5,1 % (passt). A0 +2,9 % vs. live −0,1 %:
  Binance-USDT-Kerzen kreuzen anders als Kraken-EUR (Live-Nachbau mit Kraken war exakt).

**Entscheidung (Nici, 04.12.2026):** A7 läuft als **Swing-3** (`config/ema_4h_filter.yaml`,
`rule: ema` mit `ema_band: 0.01` und `trend_timeframe: 1d`, Container `trading-swing3`,
127.0.0.1:3404, 1000 €) neben Swing-1. **Swing-2 abgeschaltet** (Stand 948,87 €, offen
4 Longs; Datenbank bleibt im Volume `swing2_state`). Puffer und Tagesfilter rechnen live
und im Backtest mit denselben Funktionen (`ema_band_direction`, `higher_tf_direction`).

## Daytrading (04.12.2026) — VOR dem Rechnen festgelegt

Anlass: Nicis Frage nach einer Strategie mit „deutlich mehr Plus, aber viel Handel",
ersatzweise „die schlechteste Strategie umdrehen".

**Umdrehen geprüft (Werkzeug-Lauf mit `tools/backtest_swing_opt.py`-Regeln, Vorzeichen
gedreht):** hilft nicht. RSI Ziel 50 normal −69 % / umgedreht −49 %, Zeit-Stopp 48 h
−71 % / −35 %, Stop 2 ATR −73 % / −38 %, 1h EMA 9/21 −78 % / −80 % (Prüfung 12/23–11/25,
0,25 %; letzte 12 Monate umgedreht ebenfalls −37 bis −73 %). Ohne Gebühr wären mehrere
umgedrehte Regeln im Plus (+26 bis +55 %): **die Verluste sind Gebühren, nicht falsche
Richtung** — die Umkehr zahlt dieselben.

**Fusion-Gebühr geprüft (04.12.2026, `GET /v1/account` mit dem Read-Key):**
`currentTier` „Tier 1", `fee 0.0025`, ein Satz für Maker und Taker; nächste Stufe
„Tier 2" 0,21 % ab 100.000 € Volumen in 30 Tagen (laut Bitpanda bis 0,02 % in Stufe 7).
Bei 1000 € Kapital bräuchte Stufe 2 das Hundertfache des Kapitals pro Monat an Umsatz.
Spread Fusion (Stichprobe 18:30): 0–3 Basispunkte, BTC/ETH teils überkreuzt — neben
25 Basispunkten Gebühr vernachlässigbar.

**Hürde:** Ein Hin und Zurück kostet 0,5 %. Ein Daytrader muss im Schnitt pro Trade
deutlich mehr als 0,5 % brutto verdienen. Darum nur Regeln, die selten, aber bei großen
Bewegungen handeln.

Kandidaten (feste Werte, keine Suche; Nachbarn in Klammern, nur zur Robustheit):
| | Regel | Handel | Ausstieg |
|---|---|---|---|
| D1 | Volatilitäts-Ausbruch: long über Tageseröffnung + 0,5 × Vortagesspanne, short unter − 0,5 × (0,3 / 0,8) | höchstens 1 je Coin und UTC-Tag | Tagesende 00:00 UTC |
| D2 | Gegenbewegung: 1h-Bewegung ≤ −3 % → long, ≥ +3 % → short (2 % / 4 %) | nach jedem Ausreißer | Ziel halbe Bewegung zurück (1,5 %) oder 6 h |
| D3 | US-Start-Ausbruch: Spanne der ersten Stunde ab 9:30 New York, Ausbruch darüber long, darunter short | höchstens 1 je Coin und Tag | 16:00 New York |
| D4 | Orderbuch-Ungleichgewicht (Binance, Recorder) | — | nur Vorstudie: 59 Tage reichen für keine Prüfung auf alten Daten; Informationskoeffizient ≥ 0,03 mit gleichem Vorzeichen in 3 Fenstern, sonst verworfen |

Aufbau wie „Swing-Optimierung": Binance-15m-Kerzen, 20 % je Coin, Hebel 1, Ausführung
nächste Eröffnung; Auswahl letzte 12 Monate, Prüfung 12/2023–11/2025; Gebühr 0,25 %,
dazu 0,10 % und 0 % (brutto) als Einordnung; Leihe 0,02 %/Tag. Zusätzlich je Regel
**nur long** — echt umsetzbar wäre auf Fusion nur das.
**Kriterium:** in Auswahl UND Prüfung mit 0,25 % im Plus und vor Swing-3
(Prüfung −19 %, Auswahl +21 %); Nachbarn ähnlich. Sonst kein Day-Bot.

### Ergebnis (04.12.2026, `tools/backtest_day.py`, D4 als Einmal-Auswertung)

D3 nur Mo–Fr (US-Börsentage) — beim Festlegen nicht ausdrücklich notiert, im Code
von Anfang an so. Rendite mit 0,25 % / 0,10 % / brutto, Trades pro Monat (0,25 %):

| Regel | Prüfung 12/23–11/25 | Auswahl 12/25–12/26 | Tr/Mon |
|---|---|---|---|
| D1 Vol-Ausbruch k 0,5 | −71 / −43 / +16 % | −54 / −26 / +6 % | 157 |
| D1 nur long | −37 / +9 / +65 % | −33 / −15 / +1 % | 81 |
| D2 Gegenbewegung 3 % | −58 / −41 / −17 % | −17 / −2 / +10 % | 81 |
| D2 nur long | −10 / +28 / +67 % | −7 / +1 / +8 % | 42 |
| D3 US-Start-Ausbruch | −67 / −26 / +62 % | −53 / −25 / +7 % | 159 |
| D3 nur long | −45 / −7 / +38 % | −33 / −13 / +4 % | 79 |
| Nachbar D2 4 % nur long | +11 / +29 / +43 % | −2 / +2 / +4 % | 18 |
| Nachbar D1 k 0,8 nur long | −10 / +30 / +70 % | −27 / −15 / −5 % | 50 |

(übrige Nachbarn: D1 k 0,3 und D2 2 % schlechter als die Hauptregeln, alle im Minus mit 0,25 %.)

D4 Orderbuch/Flow (Binance-Recorder 06.10.–04.12.2026, BTC/ETH/SOL, nächste Stunde,
Spearman-IC in drei Fenstern à 20 Tagen): kein Merkmal erfüllt |IC| ≥ 0,03 mit gleichem
Vorzeichen in allen drei (bestes: 1h-Gegenbewegung −0,033/−0,030/−0,021;
Ungleichgewicht 100 bps +0,025/+0,029/+0,012). 26,5 % der Stunden bewegen sich > 0,5 %,
8,6 % > 1 %. **Verworfen.**

**Bewertung: kein Day-Bot.**
- Keine Regel ist mit 0,25 % in beiden Zeiträumen im Plus; keine schlägt Swing-3.
- Brutto haben fast alle eine Kante (+16 bis +95 % in der Prüfung) — die Gebühr frisst
  sie bei 40–160 Trades/Monat vollständig. Mit 0,10 % kämen einige „nur long"-Regeln
  in der Prüfung (Bullenphase) ins Plus, in den letzten 12 Monaten keine deutlich.
- Am nächsten dran: Gegenbewegung nur long (D2 3 %: −10 % / −7 %; Nachbar 4 %: +11 % /
  −2 % bei nur 18 Trades/Monat). Das ist kein Daytrading mehr und besteht trotzdem nicht.
- Fazit für Fusion Stufe 1: Viel handeln und deutlich Plus machen schließen sich aus.

**Entscheidung (Nici, 04.12.2026):** Gegenbewegung 4 % nur long läuft trotzdem als
Paper-Experiment **Konter-1** (`config/snapback_15m.yaml`, `rule: snapback`, Container
`trading-konter`, 127.0.0.1:3405, 1000 €, echte Spot-Regeln). Live-Fassung = echtes
„nur long" (`snapback_state(..., long_only=True)`, Shorts blockieren keine Käufe) — das
rechnet leicht anders als die Tabelle oben: Prüfung +15,8 % (DD −13 %, 19 Tr/Mon),
Auswahl −1,1 % (DD −5 %, 9 Tr/Mon), brutto +51 % / +4,5 %. Die 5-%-Schwelle sähe
nachträglich besser aus (+36 % / +2,4 %) — bewusst NICHT gewählt (Auswahl im Nachhinein).

## Aktive Strategien (17.12.2026) — VOR dem Rechnen festgelegt

Anlass (Nici, 17.12.2026): „Alles, was die Swing-Methoden gemacht haben, ist einen
Short aufzumachen. Seit Wochen nur dieser eine Trade."

**Nachgerechnet (Kraken-EUR-Kerzen, dieselben Funktionen wie live):** stimmt.
Swing-1 ist seit dem 24.11. in BTC und ETH durchgehend short; SOL und XRP drehten
einmal für zwei Tage auf long (01.–03.12., die vier Verlust-Trades von damals).
Swing-3 hält seit dem Start am 04.12. vier Shorts und hat nie gewechselt. Die
Richtung war richtig (24.11.–17.12.: BTC −23 %, ETH −11 %, SOL −18 %, XRP −16 %) —
aber eine Regel, die „immer drin, Richtung = Trend" heißt, tut in einem
durchgehenden Trend naturgemäß nichts. Das ist kein Fehler im Bot, sondern die Bauart.

**Was „mehr handeln" bisher gekostet hat:** Jeder Versuch, dieselben vier Coins
*öfter* zu handeln, verlor an der Gebühr (0,5 % hin und zurück; siehe „Swing-2",
„Swing-Optimierung", „Daytrading"). Darum diesmal zwei andere Wege zu mehr Bewegung:

1. **Breite statt Hektik:** mehr Coins mit derselben ruhigen Regel — mehr Trades,
   ohne dass der einzelne Trade kleiner wird.
2. **Rotation:** jede Woche die Stärksten gegen die Schwächsten tauschen — handelt
   von der Bauart her regelmäßig, egal ob der Markt steigt oder fällt.
3. dazu ein Versuch direkt am Ärgernis: **Gewinne mitnehmen** statt den Short liegen lassen.

**Coins (12):** die bisherigen vier plus die acht nächstgrößten Stand 12/2023
(ohne Stablecoins, Börsen-Token, umbenannte Coins), die es auf Kraken in EUR und
bei Binance mit Historie ab 2020 gibt: BTC, ETH, SOL, XRP, ADA, DOGE, AVAX, TRX,
DOT, LINK, LTC, BCH. Rangliste aus dem Gedächtnis, von hier nicht nachprüfbar.
Ob Fusion alle zwölf führt, ist offen — der Feed streicht fehlende Paare beim Start.

Kandidaten (feste Lehrbuch-Werte, keine Suche; alle werden berichtet):

| | Regel | Coins | handelt |
|---|---|---|---|
| R1 | **Rotation:** montags 00:00 UTC nach 28-Tage-Rendite sortieren; die 2 stärksten long, die 2 schwächsten short, eine Woche halten | 12 | wöchentlich |
| R2 | **Rotation mit Vorzeichen:** wie R1, aber long nur, wenn die eigene 28-Tage-Rendite > 0 ist, short nur wenn < 0 (sonst bleibt der Platz leer) | 12 | wöchentlich |
| R3 | **Gegen-Rotation:** montags nach 7-Tage-Rendite; die 2 schwächsten long, die 2 stärksten short | 12 | wöchentlich |
| B1 | **Ausbruch breit:** Donchian 20/10 auf Tageskerzen, long über dem 20-Tage-Hoch, short unter dem 20-Tage-Tief, raus am 10-Tage-Gegenkanal; höchstens 5 Positionen | 12 | bei Ausbrüchen |
| B2 | **Swing-3 breit:** 4h EMA 20/50 mit 1-%-Puffer und Tagesfilter (unverändert), höchstens 5 Positionen | 12 | bei Trendwechseln |
| G1 | **Swing-3 mit Gewinnmitnahme:** wie Swing-3; liegt der Schlusskurs 3 × ATR 14 (4h, vom Einstieg) im Gewinn → raus; Wiedereinstieg in Trendrichtung, sobald der Schlusskurs die 4h-EMA 20 wieder berührt | 4 | öfter im Trend |

Vergleich im selben Simulator: Swing-1 (A0), Swing-3 (A7), Halten (4 und 12 Coins).
Sind mehr Signale da als Plätze: die größte 28-Tage-Bewegung in Signalrichtung zuerst
(B1), bei B2 der größte EMA-Abstand. Gehaltene Positionen werden nicht verdrängt.

Nachbarn (nur zur Robustheit, nicht zur Auswahl): R1/R2 Rückblick 14 und 56 Tage,
je 1 und je 3 Coins, Umschichten donnerstags; R3 Rückblick 3 und 14 Tage,
donnerstags; B1 Kanal 10/5 und 55/20; B2 Puffer 0,5 % und 2 %; G1 2 und 4 × ATR.

**Testaufbau** (`tools/backtest_aktiv.py`, neu): ein Depot statt Töpfe je Coin —
jede Position 20 % des aktuellen Kapitals beim Einstieg, höchstens 5 Positionen
(harte Grenze im RiskManager), Signal am Kerzenschluss, Ausführung zur nächsten
Eröffnung, 0,25 % je Seite, Leihe 0,02 %/Tag für Shorts, Hebel 1. Binance-USDT-Kerzen
(öffentlicher Datenspiegel `data-api.binance.vision`). Weil der Simulator anders
bucht als `backtest_swing_opt.py` (dort ein Topf je Coin), weichen die Zahlen für
Swing-1/-3 leicht von der Tabelle „Swing-Optimierung" ab.

Zeiträume wie bisher: **Prüfung** 01.12.2023–30.11.2025, **Auswahl** 01.12.2025–heute.
Dazu **Altdaten** 01.01.2021–30.11.2023 (Hoch 2021, Absturz 2022) — nur zur
Einordnung: die Coin-Liste stammt von 12/2023, SOL/AVAX/DOGE sind dort im Nachhinein
ausgewählt.

**Kriterien (alle müssen erfüllt sein):**
1. Prüfung UND Auswahl nach Kosten im Plus;
2. in beiden Zeiträumen vor Swing-1 (A0);
3. größter Einbruch in beiden nicht tiefer als bei Swing-3 (A7);
4. mindestens drei Viertel der Nachbarn in beiden Zeiträumen im Plus;
5. Altdaten nicht schlechter als −20 % (Warnsignal, s. o.).

**Was danach passiert (auch vorab festgelegt):** Höchstens zwei neue Paper-Bots.
Zuerst Kandidaten, die alle Kriterien erfüllen. Bleiben Plätze frei, rückt der
Kandidat mit dem besten *schlechteren* der beiden Zeiträume nach (Prüfung/Auswahl) —
dann ausdrücklich als Experiment beschriftet, wie Konter-1. Unter −20 % im
schlechteren Zeitraum rückt niemand nach.

### Ergebnis (18.12.2026, `tools/backtest_aktiv.py`)

Rendite / größter Einbruch / Eröffnungen pro Monat, 0,25 % je Seite, Leihe 0,02 %/Tag:

| | Altdaten 01/21–11/23 | Prüfung 12/23–11/25 | Auswahl 12/25–12/26 | seit 24.11. |
|---|---|---|---|---|
| A0 Swing-1 | +392 % / −42 % / 12,8 | +17,5 % / −42 % / 13,9 | −7,4 % / −32 % / 13,9 | +11,0 % |
| **A7 Swing-3** | +289 % / −62 % / 4,5 | **+15,7 %** / −46 % / 4,7 | **+22,4 %** / −23 % / 3,9 | **+15,2 %** |
| R1 Rotation 28 T | +54 % / −38 % / 7,1 | −29,9 % / −46 % / 8,0 | −30,8 % / −41 % / 7,5 | +2,0 % |
| R2 Rotation mit Vorzeichen | +106 % / −42 % / 6,2 | +18,8 % / −33 % / 6,6 | −16,2 % / −35 % / 6,2 | +7,6 % |
| R3 Gegen-Rotation 7 T | −85 % / −92 % / 14,2 | −54,9 % / −56 % / 14,2 | +12,2 % / −11 % / 13,8 | +3,6 % |
| B1 Ausbruch breit | +367 % / −62 % / 5,4 | −18,4 % / −58 % / 5,6 | +21,7 % / −29 % / 5,1 | +18,5 % |
| B2 Swing-3 breit | +1116 % / −53 % / 6,8 | +3,9 % / −44 % / 8,1 | +27,0 % / −20 % / 6,1 | +5,5 % |
| G1 Swing-3 + Gewinnmitnahme | −16 % / −68 % / 8,9 | −39,2 % / −60 % / 9,4 | −10,1 % / −29 % / 7,4 | +10,4 % |
| Halten 4 Coins | +841 % / −94 % | +115 % / −44 % | −46 % / −49 % | −18,5 % |
| Halten 12 Coins | +557 % / −89 % | +74 % / −52 % | −56 % / −60 % | −18,4 % |

Nachbarn (Prüfung / Auswahl): R1 14 T −37 / −36, 56 T +3 / −4, 1 gegen 1 −23 / −25,
3 gegen 3 +16 / −23, donnerstags **+62** / −31. R2 14 T −15 / −20, 56 T +21 / +1,
1 gegen 1 +19 / −18, 3 gegen 3 +66 / −8, donnerstags **+115** / −6. R3 3 T −12 / −19,
14 T −33 / +9, donnerstags −82 / −6. B1 10/5 −34 / +19, 55/20 +11 / +7.
B2 Puffer 0,5 % −5 / +35, 2 % +1 / +65. G1 2 ATR −43 / −7, 4 ATR −36 / −9.

Ohne Gebühr und Leihe (Prüfung / Auswahl): Swing-1 +75 / +14, Swing-3 +34 / +32,
R1 −10 / −22, R2 +46 / −7, R3 −32 / +37, B1 −6 / +34, B2 +29 / +42, G1 −21 / +1.
Mit 0,05 %/Tag Leihe: Swing-1 +8 / −12, Swing-3 +10 / +17, R2 +11 / −19, B1 −33 / +10,
B2 −4 / +20 — die Urteile bleiben, B2 rutscht in der Prüfung wieder unter null.

**Simulator nach dem ersten Lauf an den Bot angeglichen (offen gelegt):** Der erste
Lauf zog die Einstiegsgebühr sofort vom Guthaben ab; nach vier Positionen zu je 20 %
passte die fünfte dann nie hinein. Der Bot bucht die Einstiegsgebühr erst beim
Schließen (`core/portfolio.py`) und eröffnete im Probelauf am 18.12. alle fünf. Mit
der Buchung wie im Bot ändern sich nur die Regeln mit fünf Plätzen: B2 −1,1 % → +3,9 %
(Prüfung), +26,8 % → +27,0 % (Auswahl); B1 −34,1 % → −18,4 %, +24,4 % → +21,7 %.
Dass ein einziger Platz B1 um 16 Punkte verschiebt, zeigt, wie wacklig diese Zahl ist.
An den Regeln, den Kriterien und der Auswahl unten ändert die Korrektur nichts.

**Gegen die Kriterien: kein Kandidat besteht.**
- **Der beste Bot im Feld ist Swing-3 — der, über den die Beschwerde ging.** Mit B2
  die einzige Regel, die in Prüfung und Auswahl im Plus liegt, und dort die deutlich
  bessere; seit dem 24.11. hätte sie +15 % gemacht (Backtest — der Bot selbst läuft erst
  seit 04.12.), Halten −18,5 %. Der eine Short *war* der richtige Trade.
- **Gewinne mitnehmen (G1) ist die schlechteste Idee im Feld** — sogar ohne Gebühr
  (−21 % gegen +34 % in der Prüfung). Der Wiedereinstieg kommt zu spät oder gar nicht;
  die wenigen großen Trends, von denen ein Trendfolger lebt, werden abgeschnitten.
- **Rotation ist überwiegend Zufall.** Dieselbe Regel donnerstags statt montags:
  +62 % statt −30 % (R1), +115 % statt +19 % (R2) in der Prüfung. In den letzten zwölf
  Monaten sind 11 von 12 Rotations-Fassungen (R1, R2 und ihre Nachbarn) im Minus.
  Die Gegen-Rotation (R3) verliert in zwei von drei Zeiträumen mehr als die Hälfte.
- **Breite hilft nur ein bisschen.** B2 (Swing-3 auf 12 Coins) macht 50–75 % mehr
  Trades und ist in Auswahl und Altdaten vor Swing-3; in der Prüfung bleibt nach Kosten
  fast nichts übrig (+4 %, Nachbarn −5 % und +1 %) — die Altcoins sägten 2024/25 stärker.
  Erfüllt Kriterium 1, 3 und 5; verfehlt 2 (in der Prüfung hinter Swing-1) und 4 (nur
  einer von zwei Nachbarn in beiden Zeiträumen im Plus).
- B1 (Donchian breit) ist seit 24.11. etwas besser als Swing-3, verlor aber in der Prüfung.

**Nachrücker nach der festgelegten Regel** (bester schlechterer Zeitraum, Grenze −20 %):
B2 (+3,9 %), dann R2 (−16,2 %). B1 −18,4 % wäre der Dritte; R1 −30,8 %, G1 −39,2 %,
R3 −54,9 % fallen raus.

**Nebenbefund — das alte Werkzeug rechnete die Swing-Bots zu schlecht.**
`backtest_swing_opt.py` führt je Coin einen eigenen Topf, der bei jedem Trade voll
reinvestiert wird; der Bot eröffnet dagegen jede Position mit 20 % des *Gesamt*kapitals.
Nachgebaut: altes Werkzeug Swing-1 Prüfung −31,0 % (stimmt mit der Tabelle „Swing-
Optimierung"), dieselben Signale je Trade mit fester Größe +45,6 % (341 Trades, long
+93 %, short −47 %), im Depot-Simulator +17,5 %. Der Simulator ist gegen die
Trade-für-Trade-Rechnung geprüft (feste Größe: +47,0 %). Folgen:
- „Alle Swing-Regeln verlieren in der Prüfung" (04.12.) gilt so nicht: Swing-1 und
  Swing-3 liegen dort im Plus — aber weit hinter Halten (+115 %).
- Die Abschaltung von Swing-2 bleibt richtig: im Depot-Simulator −84 % in der Prüfung.
- Die Reihenfolge der Varianten vom 04.12. ist nicht neu gerechnet; long-only-Zahlen
  (Konter-1, Tagestrend) sind nicht betroffen.

**Umsetzung (18.12.2026, noch nicht ausgerollt):** zwei neue Paper-Bots mit je 1000 €,
beide ausdrücklich Experimente, die ihre Kriterien NICHT bestehen:
- **Breit-1** (`config/ema_4h_wide.yaml`, Container `trading-breit`, 127.0.0.1:3406):
  B2 — Swing-3-Regel auf zwölf Coins, fünf Plätze, größter EMA-Abstand zuerst.
- **Rotation-1** (`config/rotation.yaml`, `rule: rotation`, Container `trading-rotation`,
  127.0.0.1:3407): R2 — handelt jede Woche, Erwartung nach den Zahlen eher null bis negativ.

Swing-1 und Swing-3 laufen unverändert weiter. Der Abgleich im Bot schließt jetzt je
Durchgang erst alles, was nicht mehr zum Soll passt, und vergibt freie Plätze dann nach
Priorität (`TrendVote.priority`); für die bestehenden Bots ändert das nichts an den Signalen.

Probelauf mit echten Kraken-Kursen (18.12., lokal, je ~2 Minuten): Rotation-1 eröffnete
BTC und DOT short (keine Coin im Plus → keine Longs), Breit-1 fünf Shorts (BTC, DOGE,
SOL, XRP, ETH) von zehn Short-Signalen. Auch die neuen Bots starten also nur mit Shorts —
in einem Markt, in dem alle zwölf Coins zum Umschicht-Termin 14.12. über 28 Tage 7–26 %
verloren hatten, ist jede richtungsfolgende Regel short. Live rechnen beide mit denselben
Funktionen wie der Backtest (`strategies/rotation.py`, `ema_band_direction`).
