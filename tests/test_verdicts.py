"""Verdikte als reine Funktionen: Schwellen und jede Zahl im Text an handgesetzten Werten."""

import pytest

import lau_evaluation as ev


def test_de_und_ganz():
    assert ev.de(0.5) == "0,50" and ev.de(-0.004, 2) == "0,00" and ev.de(-0.66) == "-0,66" and ev.ganz(100000) == "100.000"


def test_haupt_warnung_ueber_der_schwelle():
    art, text = ev.verdict_haupt("hedge", 0.74, -0.004, 0.0042, 0.39)
    assert art == "warning"
    for zahl in ("0,74", "0,004", "0,39", "-0,004", "V = 0"):
        assert zahl in text


def test_haupt_schwelle_ist_exklusiv():
    assert ev.verdict_haupt("hedge", 0.01, 0, 0, 0)[0] == "info"
    assert ev.verdict_haupt("hedge", 0.0101, 0, 0, 0)[0] == "warning"


def test_haupt_lerner_ohne_swap_regret_und_nichts_geholt():
    art, text = ev.verdict_haupt("swap", -0.66, 0.31, -0.31, 0.027)
    assert art == "success" and "-0,66" in text and "0,027" in text
    art, text = ev.verdict_haupt("hedge", -0.96, 0.8, 0.01, 0.05)
    assert art == "info" and "-0,96" in text


def _z(lerner, T, alpha, eps, opt):
    return {"lerner": lerner, "T": T, "alpha": alpha, "eps": eps, "opt": opt}


def test_exp1_zaehlt_die_faelle():
    zeilen = [_z("hedge", 100, 50, 0.1, 0.10), _z("hedge", 1000, 50, 0.1, 0.80), _z("hedge", 100, 50, 0.01, 0.20), _z("hedge", 1000, 50, 0.01, 0.50),
              _z("swap", 100, 50, 0.1, -0.3), _z("swap", 1000, 50, 0.1, 0.02)]
    art, text = ev.verdict_exp1(zeilen)
    assert art == "info" and "1 von 2 Längen" in text and "1 von 2 Fällen" in text
    assert "0,10" in text and "0,80" in text and "1.000" in text


def test_exp2_zaehlt_die_umschaltpunkte():
    zeilen = [_z("hedge", 10000, 20, 0.1, -0.9), _z("hedge", 10000, 50, 0.1, 0.74), _z("hedge", 10000, 80, 0.1, 0.1), _z("swap", 10000, 50, 0.1, -0.6)]
    art, text = ev.verdict_exp2(zeilen)
    assert "50 %" in text and "0,74" in text and "2 von 3" in text and "0 von 1" in text


def _spiel(seed, ueber, fest):
    return {"seed": seed, "ueber": ueber, "ueber_fest": fest}


def test_exp3_zaehlt_nur_wechsel_und_feste():
    exp3 = {name: [_spiel(0, 0.2, 0.2), _spiel(1, 0.03, 0.0), _spiel(2, -0.1, -0.2)] for name in ("hedge", "hedge_lang", "hedge_schnell", "swap")}
    treffer = [{"seed": 7, "T": 1000, "hedge": 0.5, "swap": 0.5}, {"seed": 7, "T": 100000, "hedge": 0.02, "swap": 0.0},
               {"seed": 9, "T": 100000, "hedge": 0.001, "swap": 0.0}]
    art, text = ev.verdict_exp3(exp3, treffer)
    assert art == "info"
    assert "in 2 von 3 Spielen über V + 0,01" in text and "in 1 davon schafft das schon eine feste Ansage" in text
    assert "gelingt es in 1 von 3 Spielen" in text and "bei T = 10.000 in 1" in text
    assert "bei T = 100.000 laufen, bleibt nur das Spiel mit Zufalls-Seed 7" in text
    assert ev.bleibende_seeds(treffer, "swap") == []
    assert "bleibt kein Spiel" in ev.verdict_exp3(exp3, [{"seed": 9, "T": 100000, "hedge": 0.0, "swap": 0.0}])[1]
    assert "die Spiele mit den Zufalls-Seeds 3, 4" in ev.verdict_exp3(exp3, [{"seed": s, "T": 10, "hedge": 1.0, "swap": 0.0} for s in (4, 3)])[1]
    z = ev.zaehlungen(exp3)["hedge"]
    assert (z["ueber_001"], z["fest_001"], z["nur_wechsel_001"], z["ueber_005"]) == (2, 1, 1, 1)
    assert z["max"] == pytest.approx(0.2)
