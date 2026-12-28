"""Ränder: kurze und entartete Spiele, Gleichstände, Voraussetzungen der Sätze."""

import numpy as np
import pytest

import lau_algorithm as A
import lau_constants as C
import lau_experiments as E


@pytest.mark.parametrize("T", [1, 2, 3])
def test_sehr_kurze_spiele(T):
    u_opt, u_lrn = A.spiel(0.1)
    for lerner in A.LERNER:
        lauf = A.simuliere(u_opt, u_lrn, A.zwei_phasen(0.5, T), lerner, A.schrittweite(T))
        np.testing.assert_allclose(lauf.y.sum(axis=1), 1)
        assert np.isfinite(A.swap_regret(lauf))


@pytest.mark.parametrize("eps", C.EPS_STUFEN)
def test_keine_schwach_dominierte_spalte_des_lerners(eps):
    """Voraussetzung der Sätze von Deng u. a.; für jede Stufe des Reglers."""
    assert not E.dominierte_spalte(A.spiel(eps)[1])


def test_bei_eps_null_oder_ueber_eins_gaebe_es_eine_dominierte_spalte():
    """eps = 0: Links wird von Rechts schwach dominiert. eps > 1: Rechts von einer Mischung aus Links und Mitte."""
    assert E.dominierte_spalte(A.spiel(0.0)[1])
    assert E.dominierte_spalte(A.spiel(1.2)[1])


def test_dominanz_mit_gleichen_zeilen_und_reine_dominanz():
    assert E.dominierte_spalte(np.array([[1.0, 0.5, 0.0], [1.0, 0.5, 0.0]]))
    assert not E.dominierte_spalte(np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]))     # alle gleich: nichts wird strikt besser


def test_stackelberg_mit_gleichstand_zugunsten_des_optimierers():
    u_opt = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    u_lrn = np.zeros((2, 3))
    assert A.stackelberg(u_opt, u_lrn)[0] == pytest.approx(1.0)


@pytest.mark.parametrize("alpha", [0.05, 0.95])
def test_randstellen_des_umschaltpunkts_bei_kleinem_T(alpha):
    u_opt, u_lrn = A.spiel(0.01)
    lauf = A.simuliere(u_opt, u_lrn, A.zwei_phasen(alpha, 100), "hedge", A.schrittweite(100))
    assert -2 <= lauf.opt.mean() <= 2 and A.runden_oben(alpha, 100) in (5, 95)


def test_blum_mansour_ohne_unterlauf_beim_langen_spiel():
    u_opt, u_lrn = A.spiel(0.5)
    lauf = A.simuliere(u_opt, u_lrn, A.zwei_phasen(0.95, 20000), "swap", A.schrittweite(20000))
    assert np.all(np.isfinite(lauf.y)) and np.allclose(lauf.y.sum(axis=1), 1)


def test_raster_umfasst_8379_plaene_und_feste_ansagen():
    p1, p2, al = E.plaene()
    assert len(p1) == 8379 == 21 * 21 * 19
    assert int((p1 == p2).sum()) == 21 * 19


def test_zufallsspiel_ist_fest_und_in_0_1():
    a1, b1 = E.zufallsspiel(5)
    a2, b2 = E.zufallsspiel(5)
    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(b1, b2)
    assert a1.min() >= 0 and a1.max() < 1 and not np.array_equal(a1, E.zufallsspiel(6)[0])
