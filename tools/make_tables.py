"""Rechnet die Messreihen der drei Experimente vor und schreibt data/lau_tabellen.json.

    python tools/make_tables.py            # alles (Experiment 3 dauert lange: rund eine halbe Stunde bis Stunde)
    python tools/make_tables.py --quick    # kleine Probe (data/lau_tabellen_quick.json, nicht für Tests)

Alles ist deterministisch (ein Prozess; Zufallsspiele aus SplitMix64 mit den Seeds 0 bis 199). Experiment 3 wird nach jedem Spiel
zwischengespeichert (data/lau_tabellen_teil.json), ein Abbruch kostet also nichts. tests/test_claims.py rechnet Proben nach."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lau_algorithm as A  # noqa: E402
import lau_experiments as E  # noqa: E402


def _reihen(quick: bool):
    """(Name, Lerner, T, Faktor der Schrittweite). Faktor None: eta = Wurzel(ln 3 / T), sonst Faktor / Wurzel(T)."""
    n = 3 if quick else E.SPIELE
    return n, [(name, *werte) for name, werte in E.REIHEN_EXP3.items() if not (quick and werte[1] > 1000)]


def main(quick: bool = False) -> None:
    start = time.time()
    ziel = ROOT / "data" / ("lau_tabellen_quick.json" if quick else "lau_tabellen.json")
    teil_datei = ROOT / "data" / ("lau_tabellen_teil.json")
    ziel.parent.mkdir(exist_ok=True)
    teil = json.loads(teil_datei.read_text(encoding="utf-8")) if teil_datei.exists() and not quick else {}

    daten = {"exp1": E.experiment1(), "exp2": E.experiment2()}
    print(f"Experiment 1 und 2 fertig ({time.time() - start:.0f} s)", flush=True)

    n, reihen = _reihen(quick)
    exp3 = {}
    for name, lerner, T, faktor in reihen:
        zeilen = teil.get(name, [])
        for seed in range(len(zeilen), n):
            zeilen.append(E.bester_plan(seed, T, lerner, E.eta_fuer(T, faktor)))
            teil[name] = zeilen
            if not quick:
                teil_datei.write_text(json.dumps(teil), encoding="utf-8")
            if seed % 20 == 19 or seed == n - 1:
                z = E.zaehle_reihe(zeilen)
                print(f"{name}: {seed + 1} Spiele, Wechselplan über 0,01: {z['ueber_001']}, davon nicht fest: {z['nur_wechsel_001']} "
                      f"({time.time() - start:.0f} s)", flush=True)
        exp3[name] = zeilen
    daten["exp3"] = exp3
    daten["exp3_dominiert"] = [seed for seed in range(n) if E.dominierte_spalte(E.zufallsspiel(seed)[1])]
    daten["exp3_treffer"] = E.treffer_verlauf(exp3, quick=quick)
    print(f"Treffer nachgerechnet: {len(daten['exp3_treffer'])} ({time.time() - start:.0f} s)", flush=True)
    ziel.write_text(json.dumps(daten, ensure_ascii=False, indent=1), encoding="utf-8")
    if not quick and teil_datei.exists():
        teil_datei.unlink()
    print(f"geschrieben: {ziel} ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
