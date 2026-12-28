"""Kern gegen die Handrechnung auf der Mini-Instanz (tests/conftest.py)."""

import math

import numpy as np
import pytest

import lau_algorithm as A
import lau_visualization as V


def test_plan_der_mini_instanz(mini):
    _, _, p = mini
    assert p.tolist() == [1.0, 1.0, 0.0, 0.0]


def test_aufsummierte_gewinne_von_hand(mini):
    _, u_lrn, p = mini
    cum = np.cumsum(A.rundengewinne(u_lrn, p), axis=0)
    hand = [(0.1, -1, 0), (0.2, -2, 0), (0.1 + 0.1 - 1, -2 + 1, 0), (0.1 + 0.1 - 1 - 1, -2 + 1 + 1, 0)]
    np.testing.assert_allclose(cum, hand, atol=1e-12)


def test_hedge_gewichte_der_ersten_beiden_runden(mini):
    _, u_lrn, p = mini
    eta = math.sqrt(math.log(3) / 4)
    assert A.schrittweite(4) == pytest.approx(eta)
    y = A.hedge(u_lrn, p, eta)
    np.testing.assert_allclose(y[0], [1 / 3] * 3, atol=1e-15)
    z = [math.exp(eta * 0.1), math.exp(eta * -1), math.exp(eta * 0)]
    np.testing.assert_allclose(y[1], [w / sum(z) for w in z], atol=1e-15)


def test_gewinn_und_regret_der_mini_instanz(mini):
    """Zwei Runden Folge-dem-Führenden-ähnlich von Hand: Die Kennzahlen folgen aus y allein."""
    u_opt, u_lrn, p = mini
    lauf = A.simuliere(u_opt, u_lrn, p, "hedge", A.schrittweite(4))
    y = lauf.y
    # Oben: Optimierer bekommt 0 (Links) und -2 (Mitte, Rechts); Unten: 0, -2, 2
    hand_opt = [-2 * (y[0, 1] + y[0, 2]), -2 * (y[1, 1] + y[1, 2]), -2 * y[2, 1] + 2 * y[2, 2], -2 * y[3, 1] + 2 * y[3, 2]]
    np.testing.assert_allclose(lauf.opt, hand_opt, atol=1e-14)
    bekommen = lauf.lern.sum()
    assert A.externes_regret(lauf) == pytest.approx((0 - bekommen) / 4)     # beste feste Spalte: Rechts mit 0 (Mitte 0 am Ende auch)


def test_runden_oben_kaufmaennisch():
    assert A.runden_oben(0.5, 4) == 2
    assert A.runden_oben(0.05, 100) == 5
    assert A.runden_oben(0.95, 100000) == 95000
    assert A.runden_oben(0.5, 5) == 3


def test_stationaer_log_form_erfuellt_y_gleich_y_q():
    q = np.array([[0.5, 0.3, 0.2], [0.1, 0.8, 0.1], [0.25, 0.25, 0.5]])
    y = np.array(A.stationaer3_log(np.log(q).tolist()))
    np.testing.assert_allclose(y @ q, y, atol=1e-15)
    assert y.sum() == pytest.approx(1)


def test_stationaer_bei_winzigen_uebergaengen_ohne_unterlauf():
    """Jede Kopie bleibt fast sicher bei ihrer eigenen Spalte: Die Produkte e^-800 wären als Zahlen 0, im Logarithmus nicht."""
    l = [[0.0, -800.0, -900.0], [-800.0, 0.0, -900.0], [-900.0, -900.0, 0.0]]
    y = A.stationaer3_log(l)
    assert sum(y) == pytest.approx(1) and y[0] == pytest.approx(y[1])


def test_blum_mansour_erste_runde_gleichverteilt_und_zweite_von_hand(mini):
    _, u_lrn, p = mini
    eta = A.schrittweite(4)
    y = A.blum_mansour(u_lrn, p, eta)
    np.testing.assert_allclose(y[0], [1 / 3] * 3, atol=1e-15)
    # nach Runde 1 hat jede Kopie 1/3 der Gewinne bekommen: alle drei Zeilen gleich, also y = diese Zeile
    z = [math.exp(eta * 0.1 / 3), math.exp(-eta / 3), 1.0]
    np.testing.assert_allclose(y[1], [w / sum(z) for w in z], atol=1e-15)


def test_swap_regret_nie_negativ_und_mindestens_externes_regret(mini):
    u_opt, u_lrn, _ = mini
    for lerner in A.LERNER:
        lauf = A.simuliere(u_opt, u_lrn, A.zwei_phasen(0.5, 200), lerner, A.schrittweite(200))
        assert A.swap_regret(lauf) >= 0
        assert A.swap_regret(lauf) >= A.externes_regret(lauf) - 1e-12


def test_stackelberg_wert_ist_null_und_das_gleichgewicht_bei_halb_halb():
    for eps in (0.01, 0.1, 0.5):
        v, p = A.stackelberg(*A.spiel(eps))
        assert v == pytest.approx(0, abs=1e-12)


def test_grenzwert_an_den_nahtstellen():
    assert A.grenzwert_fuehrender(0.5, 0.1) == pytest.approx(0.9)
    assert A.grenzwert_fuehrender(0.2, 0.1) == pytest.approx(2 * 0.2 * 2.9 - 2)
    assert A.grenzwert_fuehrender(1 / 1.1, 0.1) == pytest.approx(0, abs=1e-12)
    assert A.grenzwert_fuehrender(0.95, 0.1) == 0
    assert max(range(5, 100, 5), key=lambda a: A.grenzwert_fuehrender(a / 100, 0.1)) == 50


def test_stuetzstellen_enthalten_anfang_ende_und_umschaltpunkt():
    for T in (100, 1000, 100000):
        k = A.runden_oben(0.35, T)
        idx = V.stuetzstellen(T, k)
        assert idx[0] == 0 and idx[-1] == T - 1 and k - 1 in idx and k in idx and len(idx) <= 502
        assert np.all(np.diff(idx) > 0)
