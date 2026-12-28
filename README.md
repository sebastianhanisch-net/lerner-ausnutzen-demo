# Einen Lerner ausnutzen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-lerner-ausnutzen-demo.streamlit.app/)**

Eine Konzepte-Demo zur Spieltheorie für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Zwei spielen viele Runden ein kleines Spiel. Der **Lerner** wählt seine Spalte nach einem Regret-Verfahren,
der **Optimierer** kennt dieses Verfahren, die Auszahlungen des Lerners und die Zahl der Runden. Anschluss an [Regret lernen](https://sebastianhanisch-noregret-demo.streamlit.app/) und
[korreliertes Gleichgewicht](https://sebastianhanisch-korreliert-demo.streamlit.app/) (Swap-Regret).

## Warum dieses Problem

Wer ein No-Regret-Verfahren benutzt, kommt auf lange Sicht im Mittel nicht schlechter weg als mit der besten festen Wahl im Rückblick. Das sagt noch nichts darüber, was ein Gegner herausholen kann, der das Verfahren kennt. Die Kernfrage:
**Was holt ein Gegner heraus, der weiß, dass du nach Regret lernst?** In einem passenden Spiel und gegen einen Lerner wie Hedge (mean-based: Spalten, die weit zurückliegen, spielt er kaum) auf lange Sicht mehr als mit jeder festen Ansage, obwohl sein externes Regret gegen 0 geht. Ein Lerner ohne Swap-Regret und ohne private Information ist auf lange Sicht davor geschützt (Theorem 7).

## Modell

Jede Zelle: (Auszahlung des Optimierers, Auszahlung des Lerners). ε ist eine kleine Zahl, Standard 0,1.

| | Links | Mitte | Rechts |
|---|---|---|---|
| Oben | 0, ε | −2, −1 | −2, 0 |
| Unten | 0, −1 | −2, 1 | 2, 0 |

Das Spiel stammt aus Deng, Schneider und Sivan (arXiv 1909.13861v2, Abschnitt 4.1, Tabelle 1). Dort steht statt ε der Wert √γ, der mit dem Horizont schrumpft; das feste ε ist eine Abwandlung dieser Demo.

* **Stackelberg-Wert V = 0:** Die beste feste Ansage gegen einen bestmöglich antwortenden Lerner bringt dem Optimierer 0.
* **Plan:** ein Anteil α der Runden Oben, danach Unten. Er schaut nicht auf die Züge des Lerners.
* **Hedge:** Gewicht je Spalte proportional zu exp(η · aufsummierter Gewinn), η = √(ln 3 / T), volle Rückmeldung.
* **Ohne Swap-Regret:** Blum und Mansour (drei Hedge-Kopien, gespielt wird die stationäre Verteilung; JMLR 8, 2007, Abschnitt 3).

Gerechnet wird mit erwarteten Auszahlungen; die Hauptansicht und die Experimente 1 und 2 enthalten keinen Zufall.

## Befunde (gemessen)

Gewinn des Optimierers je Runde, Umschalten nach der Hälfte (`test_exp1_tabelle_und_nachrechnung`):

| | T = 100 | 1.000 | 10.000 | 100.000 |
|---|---|---|---|---|
| Hedge, ε = 0,1 | 0,09 | 0,48 | 0,74 | 0,85 |
| Hedge, ε = 0,01 | 0,08 | 0,38 | 0,52 | 0,67 |
| Blum/Mansour, ε = 0,1 | -0,33 | -0,37 | -0,66 | -0,82 |
| Blum/Mansour, ε = 0,01 | -0,34 | -0,35 | -0,48 | -0,58 |

| Frage | Befund | Test |
|---|---|---|
| Was holt der Plan gegen Hedge? | Bei T = 10.000 und ε = 0,1 sind es 0,74 je Runde (V = 0). Der Lerner selbst liegt bei -0,004 je Runde und hat ein externes Regret von 0,004. Sein Swap-Regret ist 0,39: Er hätte in den Runden, in denen er Rechts spielte, besser Mitte gespielt. | `test_standardfall`, `test_swap_regret_stammt_aus_den_rechts_runden` |
| Wie lang muss das Spiel sein? | Der Gewinn gegen Hedge steigt mit T. Der Grenzwert für sehr lange Spiele ist 1 − ε, bei ε = 0,1 also 0,90. Mit ε = 0,01 ist der Grenzwert höher (0,99), gemessen liegt der Gewinn aber in 10 von 10 Längen (T = 100 bis 100.000) unter dem Wert bei ε = 0,1. | `test_exp1_zaehlungen` |
| Ohne Swap-Regret? | Derselbe Plan liegt in 20 von 20 Fällen (10 Längen, zwei ε) unter V. Bei T = 10.000 und ε = 0,1: -0,66 für den Optimierer, +0,31 für den Lerner, Swap-Regret 0,027. Das prüft nur diesen Plan; die obere Grenze V gilt nach Theorem 7 für jeden Plan, aber erst im Grenzwert. | `test_lerner_ohne_swap_regret_beim_standardfall`, `test_exp1_zaehlungen` |
| Wann umschalten? | Bei T = 10.000, ε = 0,1 liegt der Gewinn gegen Hedge in 9 von 19 Umschaltpunkten (40 bis 80 Prozent Oben) über V + 0,01, am höchsten bei 50 Prozent. Bei 5 Prozent sind es -1,76: Der Lerner wechselt zu Mitte. Gegen Blum/Mansour liegt kein Umschaltpunkt über V + 0,01. | `test_exp2_zaehlungen` |
| In beliebigen Spielen? | Von den Zufallsspielen, in denen gegen Hedge bei T = 1.000 oder 10.000 erst der Wechsel über V + 0,01 bringt, liegt bei T = 100.000 derselbe Plan nur noch in einem darüber (Seed 128); siehe unten. | `test_exp3_*` |

### Zufallsspiele

200 Spiele mit 2 Zeilen und 3 Spalten, alle Auszahlungen gleichverteilt in [0, 1) (SplitMix64, Zufalls-Seeds 0 bis 199). Je Spiel der beste von 8.379 Zwei-Phasen-Plänen (Anteil Oben je Phase in 21 Stufen, 19 Umschaltpunkte),
zum Vergleich die beste feste Ansage darunter. Zählungen über die 200 Spiele:

| Lerner | Wechselplan über V + 0,01 | feste Ansage über V + 0,01 | nur mit Wechsel über V + 0,01 | nur mit Wechsel über V + 0,05 | größter Abstand zu V |
|---|---|---|---|---|---|
| Hedge, T = 1.000 | 27 | 24 | 3 | 0 | 0,281 |
| Hedge, T = 10.000 | 15 | 14 | 1 | 0 | 0,166 |
| Hedge schneller (η = 30/√T), T = 1.000 | 3 | 2 | 1 | 1 | 0,065 |
| Blum/Mansour, T = 1.000 | 30 | 29 | 1 | 0 | 0,328 |

* **Über V zu liegen heißt hier meist nur, dass der Lerner noch nicht so weit ist.** Er startet gleichverteilt und passt sich mit η = √(ln 3 / T) langsam an. Dann liegt schon eine feste Ansage über V (in 24 der 27 Treffer bei T = 1.000). Mit der schnelleren Schrittweite 30/√T bringt die beste feste Ansage höchstens 0,021 über V, und der Wechselplan liegt nur in 3 Spielen über V + 0,01.
* **Die Treffer „nur mit Wechsel“ bei Hedge, T = 1.000 (Seeds 57, 59, 75) halten nicht:** Dieselben Pläne liegen bei T = 100.000 bei 0,0015, -0,008 und -0,011. Gegen Blum/Mansour liegen sie bei T = 1.000 sogar höher (0,042, 0,030 und 0,033).
* **Seed 128 hält:** Beim schnellen Hedge liegt der Plan bei T = 1.000, 10.000 und 100.000 bei 0,065, 0,070 und 0,071. Beim Hedge der Demo liegt der bei T = 10.000 gesuchte Plan bei T = 100.000 bei 0,051. Gegen Blum/Mansour liegen dieselben Pläne dort bei -0,49 und -0,33.
* **Deutung, nicht gemessen:** In 188 der 200 Spiele hat der Lerner eine Spalte, die nie besser ist als eine Mischung der beiden anderen. Auf lange Sicht bleiben dann zwei Spalten, und mit zweien ist nach Theorem 8 nichts über V zu holen.
* Die Pläne wurden bei T = 1.000 bzw. 10.000 gesucht und bei längeren Spielen nicht neu gesucht. Ob in anderen Spielen erst sehr lange Spiele einen Wechselplan hervorbringen, ist nicht gemessen.

## Ehrliche Grenzen

* Der Optimierer kennt die Auszahlungen des Lerners, sein Verfahren und T. Ohne diese Kenntnis wurde nichts gemessen.
* „No-Regret heißt ausnutzbar“ ist als allgemeine Aussage falsch: Es kommt auf Spiel und Verfahren an (Deng u. a., Theoreme 5, 8, 9; Brown u. a., arXiv 2305.19496, Theoreme 4 und 5). Hedge mit η = √(ln 3 / T) ist mean-based (Braverman u. a., arXiv 1711.09176, Theorem D.1).
* Nur Zwei-Phasen-Pläne. Gegen ein eigens gebautes Verfahren ohne externes Regret wären in diesem Spiel bei ε = 0,1 bis zu 1,05 je Runde möglich (lineares Programm nach Brown u. a., Theorem 4); der Plan hat den Grenzwert 0,90.
* Hat der Lerner private Information, reicht kleines Swap-Regret je Typ nicht in jedem Spiel als Schutz (Mansour u. a., arXiv 2205.08562, Theorem 10).
* Den besten Plan zu berechnen ist im Allgemeinen schwer (Assos, Dagan, Rajaraman, arXiv 2503.04202, Theorem 1.1: Hedge, Spiele, deren Aktionszahl mit T wächst). Hier nicht untersucht.
* Kein Lerner mit Banditen-Rückmeldung (EXP3), keine Auktion mit lernenden Bietern, kein Stackelberg-Rechnen an sich.

## Verifikation

* **Kern:** Handrechnung auf der Mini-Instanz (T = 4, `tests/conftest.py`), Randfälle.
* **Orakel** (`tests/test_oracle_lerner_ausnutzen.py`): Stackelberg-Wert gegen LP je Spalte und Raster, stationäre Verteilung gegen Potenziteration und Gleichungssystem, Hedge gegen Schleifenfassung, Folge-dem-Führenden gegen den Grenzwert 1 − ε und die Formel an acht Werten von α, Swap-Regret gegen alle 27 Umschreibungen, Höchstwert ohne externes Regret gegen scipy, schnelle Rasterrechnung gegen Einzelläufe.
* **Zahlen:** `tests/test_claims.py` rechnet Experiment 2 nach, Experiment 1 an 4 von 10 Längen und Experiment 3 an Proben.
* **Oberfläche:** AppTest je Preset und Regler-Rand, Layout, Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `lau_algorithm.py` | Spiel, Hedge, Blum/Mansour, Regret, Stackelberg-Wert, Grenzwerte |
| `lau_experiments.py` | Messreihen der Experimente, Zufallsspiele, Planraster |
| `lau_evaluation.py` | Kennzahlen, Verdikte, Laden der Tabellen |
| `lau_visualization.py` | Abbildungen |
| `lau_constants.py`, `lau_presets.py`, `lau_layout.py` | Regler, Presets, fester Kopf |
| `lau_pdf_export.py` | PDF-Bericht |
| `lau_rng.py` | SplitMix64 (Kopie der Vorlage) |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `tools/make_tables.py`, `data/lau_tabellen.json` | vorgerechnete Messreihen |
| `tests/` | Tests |

## Lokal ausführen

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.port 17361
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Spieltheorie: von Nash bis Myerson-Satterthwaite](https://sebastianhanisch.net/konzepte-spieltheorie.html).
