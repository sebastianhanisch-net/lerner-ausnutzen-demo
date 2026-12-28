"""Jede Zahl aus README und App wird hier nachgerechnet bzw. gegen die vorgerechnete Tabelle gehalten.

Die Messreihen stehen in data/lau_tabellen.json (tools/make_tables.py). Ein Teil davon wird hier mit dem Code der Demo nachgerechnet:
Experiment 1 und 2 vollständig bis T = 10.000 (die längeren Läufe für T = 100.000 an den beiden ε), Experiment 3 an Proben."""

from pathlib import Path

import numpy as np
import pytest

import lau_algorithm as A
import lau_constants as C
import lau_evaluation as ev
import lau_experiments as E

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def tab():
    return ev.lade_tabellen()


def _eins(zeilen, **f):
    treffer = ev.reihe(zeilen, **f)
    assert len(treffer) == 1, f
    return treffer[0]


# --- Hauptansicht ----------------------------------------------------------------------------------------------------------------------


def test_standardfall():
    a = ev.analyse(ev.Settings())
    assert (ev.de(a.opt), ev.de(a.lern, 3), ev.de(a.regret, 3), ev.de(a.swap)) == ("0,74", "-0,004", "0,004", "0,39")
    assert a.V == pytest.approx(0, abs=1e-12)


def test_lerner_ohne_swap_regret_beim_standardfall():
    a = ev.analyse(ev.Settings("swap"))
    assert (ev.de(a.opt), ev.de(a.lern), ev.de(a.swap, 3)) == ("-0,66", "0,31", "0,027")
    assert a.regret < 0


def test_kurzes_spiel_und_zu_frueh_umgeschaltet():
    assert ev.de(ev.analyse(ev.Settings(T=100)).opt) == "0,09"
    a = ev.analyse(ev.Settings(alpha=20))
    assert ev.de(a.opt) == "-0,96"
    assert a.lauf.y[-1, 1] > 0.9          # am Ende spielt der Lerner fast nur Mitte


def test_am_ende_des_standardfalls_holt_der_lerner_mitte_gerade_auf():
    """App: Rechts steht nach dem Umschalten zwischendurch an der Spitze."""
    a = ev.analyse(ev.Settings())
    k = a.k
    assert a.lauf.y[k - 1, 0] > 0.9                  # erste Phase: Links
    assert a.lauf.y[int(0.8 * a.settings.T), 2] > 0.9  # später: Rechts


def test_swap_regret_stammt_aus_den_rechts_runden():
    """README: Er hätte in den Runden, in denen er Rechts spielte, besser Mitte gespielt."""
    a = ev.analyse(ev.Settings())
    m = a.lauf.y.T @ a.lauf.gewinne
    zuwachs = m.max(axis=1) - np.diag(m)
    assert int(np.argmax(m[2])) == 1 and zuwachs[2] / zuwachs.sum() > 0.9
    assert ev.de(A.grenzwert_fuehrender(0.5, 0.1) / 2) == "0,45"


# --- Experiment 1 ------------------------------------------------------------------------------------------------------------------------


EXP1 = {  # (Lerner, eps): Werte bei T = 100, 1.000, 10.000, 100.000
    ("hedge", 0.1): ("0,09", "0,48", "0,74", "0,85"),
    ("hedge", 0.01): ("0,08", "0,38", "0,52", "0,67"),
    ("swap", 0.1): ("-0,33", "-0,37", "-0,66", "-0,82"),
    ("swap", 0.01): ("-0,34", "-0,35", "-0,48", "-0,58"),
}


@pytest.mark.parametrize("schluessel", list(EXP1))
def test_exp1_tabelle_und_nachrechnung(tab, schluessel):
    lerner, eps = schluessel
    for T, text in zip((100, 1000, 10000, 100000), EXP1[schluessel]):
        z = _eins(tab["exp1"], lerner=lerner, eps=eps, T=T)
        assert ev.de(z["opt"]) == text
        frisch = E.lauf_kennzahlen(lerner, T, 50, eps)
        assert frisch["opt"] == pytest.approx(z["opt"], abs=1e-6)
    zeile = "| " + ("Hedge" if lerner == "hedge" else "Blum/Mansour") + f", ε = {ev.de(eps, 2 if eps == 0.01 else 1)} | " + " | ".join(EXP1[schluessel]) + " |"
    assert zeile in README


def test_exp1_zaehlungen(tab):
    h1, h2 = ev.reihe(tab["exp1"], lerner="hedge", eps=0.1), ev.reihe(tab["exp1"], lerner="hedge", eps=0.01)
    assert [z["T"] for z in h1] == list(E.T_STUFEN) == list(C.T_STUFEN)
    assert all(b["opt"] < a["opt"] for a, b in zip(h1, h2))                  # 10 von 10
    assert all(a["opt"] < b["opt"] for a, b in zip(h1, h1[1:]))              # steigt mit T
    assert all(z["opt"] < 0 for z in ev.reihe(tab["exp1"], lerner="swap"))   # 20 von 20
    assert "in 10 von 10 Längen" in README and "in 20 von 20 Fällen" in README
    text = ev.verdict_exp1(tab["exp1"])[1]
    assert "10 von 10 Längen" in text and "20 von 20 Fällen" in text


# --- Experiment 2 ------------------------------------------------------------------------------------------------------------------------


def test_exp2_alle_umschaltpunkte_nachgerechnet(tab):
    for z in tab["exp2"]:
        frisch = E.lauf_kennzahlen(z["lerner"], z["T"], z["alpha"], z["eps"])
        assert frisch["opt"] == pytest.approx(z["opt"], abs=1e-6), (z["lerner"], z["alpha"])
    assert len(tab["exp2"]) == 2 * 19


def test_exp2_zaehlungen(tab):
    h, s = ev.reihe(tab["exp2"], lerner="hedge"), ev.reihe(tab["exp2"], lerner="swap")
    ueber = [z["alpha"] for z in h if z["opt"] > C.GEWINN_SCHWELLE]
    assert ueber == list(range(40, 85, 5))
    assert max(h, key=lambda z: z["opt"])["alpha"] == 50
    assert not [z for z in s if z["opt"] > C.GEWINN_SCHWELLE]
    assert ev.de(min(z["opt"] for z in h)) == "-1,76" and min(h, key=lambda z: z["opt"])["alpha"] == 5
    assert ev.analyse(ev.Settings(alpha=5)).lauf.y[-1, 1] > 0.9           # README: Der Lerner wechselt zu Mitte
    assert "9 von 19" in README and "40 bis 80" in README
    text = ev.verdict_exp2(tab["exp2"])[1]
    assert "9 von 19" in text and "0 von 19" in text and "50 %" in text


# --- Weitere Sätze -------------------------------------------------------------------------------------------------------------------------


def test_hoechstwert_und_grenzwert_im_text():
    assert ev.de(A.schranke_no_regret(0.1)) == "1,05" and ev.de(1 - 0.1) == "0,90"
    assert "1,05" in README and "0,90" in README


# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------


ZAEHLUNG = {  # Reihe: (Wechsel > 0,01, fest > 0,01, nur Wechsel > 0,01, nur Wechsel > 0,05, größter Abstand)
    "hedge": (27, 24, 3, 0, "0,281"),
    "hedge_lang": (15, 14, 1, 0, "0,166"),
    "hedge_schnell": (3, 2, 1, 1, "0,065"),
    "swap": (30, 29, 1, 0, "0,328"),
}


@pytest.mark.parametrize("name", list(ZAEHLUNG))
def test_exp3_zaehlungen(tab, name):
    z = E.zaehle_reihe(tab["exp3"][name])
    assert [r["seed"] for r in tab["exp3"][name]] == list(range(200))
    erwartet = ZAEHLUNG[name]
    assert (z["ueber_001"], z["fest_001"], z["nur_wechsel_001"], z["nur_wechsel_005"], ev.de(z["max"], 3)) == erwartet
    namen = {"hedge": "Hedge, T = 1.000", "hedge_lang": "Hedge, T = 10.000", "hedge_schnell": "Hedge schneller (η = 30/√T), T = 1.000", "swap": "Blum/Mansour, T = 1.000"}
    assert f"| {namen[name]} | " + " | ".join(map(str, erwartet)) + " |" in README


def test_exp3_treffer_die_nicht_halten_und_der_eine_der_haelt(tab):
    nur = {name: [r["seed"] for r in z if E.nur_mit_wechsel(r, 0.01)] for name, z in tab["exp3"].items()}
    assert nur == {"hedge": [57, 59, 75], "hedge_lang": [128], "hedge_schnell": [128], "swap": [75]}
    t = {(r["reihe"], r["seed"], r["T"]): r for r in tab["exp3_treffer"]}
    assert len(t) == len(tab["exp3_treffer"]) == 15
    lang = [t[("hedge", s, 100000)]["hedge"] for s in (57, 59, 75)]
    assert lang[0] == pytest.approx(0.0015, abs=3e-4) and [ev.de(x, 3) for x in lang[1:]] == ["-0,008", "-0,011"]
    assert [ev.de(t[("hedge", s, 1000)]["swap"], 3) for s in (57, 59, 75)] == ["0,042", "0,030", "0,033"]
    assert [ev.de(t[("hedge_schnell", 128, T)]["hedge"], 3) for T in E.T_TREFFER] == ["0,065", "0,070", "0,071"]
    assert ev.de(t[("hedge_lang", 128, 100000)]["hedge"], 3) == "0,051"
    assert [ev.de(t[(n, 128, 100000)]["swap"]) for n in ("hedge_schnell", "hedge_lang")] == ["-0,49", "-0,33"]
    assert ev.bleibende_seeds(tab["exp3_treffer"], "hedge") == [128]
    assert ev.bleibende_seeds(tab["exp3_treffer"], "swap") == []


def test_exp3_feste_ansage_und_dominierte_spalten(tab):
    assert ev.de(E.zaehle_reihe(tab["exp3"]["hedge_schnell"])["max_fest"], 3) == "0,021"
    assert tab["exp3_dominiert"] == [s for s in range(200) if E.dominierte_spalte(E.zufallsspiel(s)[1])]
    assert len(tab["exp3_dominiert"]) == 188 and 128 not in tab["exp3_dominiert"]
    assert "188 der 200" in README
    text = ev.verdict_exp3(tab["exp3"], tab["exp3_treffer"])[1]
    for stueck in ("in 27 von 200", "in 24 davon", "in 3 von 200", "bei T = 10.000 in 1", "Zufalls-Seed 128", "in 30 Spielen"):
        assert stueck in text


@pytest.mark.parametrize("name, seed", [("hedge", 57), ("hedge", 97), ("hedge_schnell", 128), ("swap", 75)])
def test_exp3_probe_neu_gesucht(tab, name, seed):
    """Der beste Plan eines Spiels wird noch einmal über alle 8.379 Pläne gesucht."""
    lerner, T, faktor = E.REIHEN_EXP3[name]
    frisch = E.bester_plan(seed, T, lerner, E.eta_fuer(T, faktor))
    alt = tab["exp3"][name][seed]
    assert frisch["ueber"] == pytest.approx(alt["ueber"], abs=1e-8) and frisch["ueber_fest"] == pytest.approx(alt["ueber_fest"], abs=1e-8)


def test_exp3_treffer_nachgerechnet(tab):
    for r in tab["exp3_treffer"]:
        if r["T"] > 10000:
            continue
        lerner, T, faktor = E.REIHEN_EXP3[r["reihe"]]
        z = tab["exp3"][r["reihe"]][r["seed"]]
        for gegen in A.LERNER:
            wert = E.plan_gewinn(r["seed"], z["p1"], z["p2"], z["alpha"], r["T"], gegen, E.eta_fuer(r["T"], faktor))
            assert wert == pytest.approx(r[gegen], abs=1e-6), (r, gegen)
