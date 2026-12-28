"""Orakel: jeder Kernbaustein gegen einen anderen Rechenweg (scipy-LP, Potenziteration, Schleifen, Aufzählung)."""

import itertools
import math

import numpy as np
import pytest

import lau_algorithm as A
import lau_experiments as E
from lau_rng import SplitMix64

scipy_optimize = pytest.importorskip("scipy.optimize")


def stackelberg_lp(u_opt, u_lrn):
    """Je Spalte j ein LP: beste Mischung, gegen die j eine beste Antwort ist."""
    bestes = -math.inf
    for j in range(3):
        c = [-u_opt[0, j], -u_opt[1, j]]
        a_ub = [[u_lrn[0, k] - u_lrn[0, j], u_lrn[1, k] - u_lrn[1, j]] for k in range(3)]
        res = scipy_optimize.linprog(c, A_ub=a_ub, b_ub=[0, 0, 0], A_eq=[[1, 1]], b_eq=[1], bounds=[(0, 1)] * 2, method="highs")
        if res.status == 0:
            bestes = max(bestes, -res.fun)
    return bestes


def stackelberg_raster(u_opt, u_lrn, n=20001):
    p = np.linspace(0, 1, n)
    w2 = np.outer(p, u_lrn[0]) + np.outer(1 - p, u_lrn[1])
    w1 = np.outer(p, u_opt[0]) + np.outer(1 - p, u_opt[1])
    return float(np.where(w2 >= w2.max(axis=1, keepdims=True) - 1e-9, w1, -1e9).max())


def test_stackelberg_gegen_lp_und_raster():
    spiele = [A.spiel(e) for e in (0.01, 0.1, 0.3, 0.5)] + [E.zufallsspiel(s) for s in range(60)]
    for u_opt, u_lrn in spiele:
        v = A.stackelberg(u_opt, u_lrn)[0]
        assert v == pytest.approx(stackelberg_lp(u_opt, u_lrn), abs=1e-7)
        assert v >= stackelberg_raster(u_opt, u_lrn) - 1e-7
        assert v <= stackelberg_raster(u_opt, u_lrn) + 2e-3


def _hedge_schleife(u_lrn, p, eta):
    s = [0.0, 0.0, 0.0]
    aus = []
    for pt in p:
        m = max(s)
        w = [math.exp(eta * (x - m)) for x in s]
        aus.append([x / sum(w) for x in w])
        for j in range(3):
            s[j] += pt * u_lrn[0][j] + (1 - pt) * u_lrn[1][j]
    return np.array(aus)


def test_hedge_gegen_schleifenfassung():
    _, u_lrn = A.spiel(0.1)
    p = A.zwei_phasen(0.35, 500, 0.8, 0.1)
    np.testing.assert_allclose(A.hedge(u_lrn, p, 0.2), _hedge_schleife(u_lrn, p, 0.2), atol=1e-12)


def _potenziteration(q, n=20000):
    y = np.full(len(q), 1 / len(q))
    for _ in range(n):
        y = y @ q
    return y


def test_stationaere_verteilung_gegen_potenziteration():
    g = SplitMix64(7)
    for _ in range(200):
        q = np.array([[g.random() + 0.01 for _ in range(3)] for _ in range(3)])
        q /= q.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(A.stationaer3_log(np.log(q).tolist()), _potenziteration(q, 500), atol=1e-10)


def _blum_mansour_unabhaengig(u_lrn, p, eta):
    """Stationäre Verteilung per linearem Gleichungssystem statt Spannbaum-Formel."""
    w = np.zeros((3, 3))
    aus = []
    for pt in p:
        q = np.exp(eta * w - (eta * w).max(axis=1, keepdims=True))
        q /= q.sum(axis=1, keepdims=True)
        m = np.vstack([(q.T - np.eye(3))[:2], np.ones(3)])
        y = np.linalg.solve(m, [0, 0, 1])
        aus.append(y)
        g = pt * u_lrn[0] + (1 - pt) * u_lrn[1]
        w += np.outer(y, g)
    return np.array(aus)


def test_blum_mansour_gegen_gleichungssystem():
    _, u_lrn = A.spiel(0.1)
    for eta, p in ((0.05, A.zwei_phasen(0.5, 800)), (0.3, A.zwei_phasen(0.3, 300, 0.9, 0.2))):
        np.testing.assert_allclose(A.blum_mansour(u_lrn, p, eta), _blum_mansour_unabhaengig(u_lrn, p, eta), atol=1e-9)


@pytest.mark.parametrize("eps", [0.1, 0.01])
def test_folge_dem_fuehrenden_erreicht_eins_minus_eps(eps):
    u_opt, u_lrn = A.spiel(eps)
    T = 20000
    p = A.zwei_phasen(0.5, T)
    y = A.folge_dem_fuehrenden(u_opt, u_lrn, p)
    ertrag = float((y * A.rundengewinne(u_opt, p)).sum(axis=1).mean())
    assert ertrag == pytest.approx(1 - eps, abs=2e-3)


@pytest.mark.parametrize("alpha", [0.1, 0.2, 0.35, 0.5, 0.6, 0.8, 0.9, 0.95])
def test_grenzformel_gegen_folge_dem_fuehrenden(alpha):
    u_opt, u_lrn = A.spiel(0.1)
    T = 20000
    p = A.zwei_phasen(alpha, T)
    y = A.folge_dem_fuehrenden(u_opt, u_lrn, p)
    assert float((y * A.rundengewinne(u_opt, p)).sum(axis=1).mean()) == pytest.approx(A.grenzwert_fuehrender(alpha, 0.1), abs=2e-3)


def test_swap_regret_gegen_alle_27_umschreibungen():
    u_opt, u_lrn = A.spiel(0.1)
    for lerner in A.LERNER:
        lauf = A.simuliere(u_opt, u_lrn, A.zwei_phasen(0.4, 300, 0.9, 0.15), lerner, A.schrittweite(300))
        werte = []
        for f in itertools.product(range(3), repeat=3):
            werte.append(sum(lauf.y[t, j] * (lauf.gewinne[t, f[j]] - lauf.gewinne[t, j]) for t in range(lauf.T) for j in range(3)) / lauf.T)
        assert len(werte) == 27
        assert A.swap_regret(lauf) == pytest.approx(max(werte), abs=1e-10)


def test_externes_regret_gegen_feste_spalten():
    u_opt, u_lrn = A.spiel(0.1)
    lauf = A.simuliere(u_opt, u_lrn, A.zwei_phasen(0.5, 300), "hedge", A.schrittweite(300))
    feste = [sum(lauf.gewinne[t, j] for t in range(300)) - sum(lauf.lern) for j in range(3)]
    assert A.externes_regret(lauf) == pytest.approx(max(feste) / 300, abs=1e-12)


@pytest.mark.parametrize("eps", [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5])
def test_schranke_ohne_externes_regret_gegen_lp(eps):
    """max Optimierer-Ertrag über gemeinsame Verteilungen (Zeile, Spalte), bei denen keine feste Spalte den Lerner besserstellt."""
    u_opt, u_lrn = A.spiel(eps)
    zellen = [(i, j) for i in range(2) for j in range(3)]
    c = [-u_opt[i, j] for i, j in zellen]
    a_ub = [[u_lrn[i, k] - u_lrn[i, j] for i, j in zellen] for k in range(3)]
    res = scipy_optimize.linprog(c, A_ub=a_ub, b_ub=[0] * 3, A_eq=[[1] * 6], b_eq=[1], bounds=[(0, 1)] * 6, method="highs")
    assert res.status == 0
    assert -res.fun == pytest.approx(A.schranke_no_regret(eps), abs=1e-7)


@pytest.mark.parametrize("lerner", A.LERNER)
def test_raster_fassung_gegen_einzelrechnung(lerner):
    """Die schnelle Fassung für viele Pläne (Experiment 3) gegen `simuliere`, auf zufälligen Plänen und Spielen."""
    p1, p2, al = E.plaene()
    g = SplitMix64(11)
    wahl = np.array([g.below(len(p1)) for _ in range(25)])
    T = 300 if lerner == "swap" else 700
    for seed in (3, 128):
        u_opt, u_lrn = E.zufallsspiel(seed)
        schnell = E.raster_gewinne(u_opt, u_lrn, T, lerner, p1[wahl], p2[wahl], al[wahl])
        einzeln = [A.simuliere(u_opt, u_lrn, A.zwei_phasen(al[i], T, p1[i], p2[i]), lerner, A.schrittweite(T)).opt.mean() for i in wahl]
        np.testing.assert_allclose(schnell, einzeln, atol=1e-10)


def test_feste_ansage_holt_gegen_hedge_nie_mehr_als_null():
    """In diesem Spiel ist jede Runde gegen Hedge höchstens 0, solange der Optimierer dieselbe Mischung spielt (Beweis: Bei p <= 1/2
    für Unten ist jede Zelle höchstens 0; bei p > 1/2 hat Mitte mindestens so viel Gewicht wie Rechts)."""
    u_opt, u_lrn = A.spiel(0.1)
    for p_oben in np.linspace(0, 1, 101):
        for T, eta in ((100, A.schrittweite(100)), (3000, A.schrittweite(3000)), (500, 1.0)):
            lauf = A.simuliere(u_opt, u_lrn, np.full(T, p_oben), "hedge", eta)
            assert lauf.opt.max() <= 1e-12, (p_oben, T, eta)


def test_dominierte_spalte_gegen_lp():
    """Schwach dominiert: Es gibt eine Mischung der anderen mit Zuwachs >= 0 in jeder Zeile und Summe > 0."""
    treffer = 0
    for seed in range(200):
        _, u = E.zufallsspiel(seed)
        lp = False
        for j in range(3):
            k, l = [i for i in range(3) if i != j]
            res = scipy_optimize.linprog([-(u[0, k] + u[1, k]), -(u[0, l] + u[1, l])],
                                         A_ub=[[-u[0, k], -u[0, l]], [-u[1, k], -u[1, l]]], b_ub=[-u[0, j], -u[1, j]],
                                         A_eq=[[1, 1]], b_eq=[1], bounds=[(0, 1)] * 2, method="highs")
            if res.status == 0 and -res.fun > u[0, j] + u[1, j] + 1e-7:
                lp = True
        assert E.dominierte_spalte(u) == lp, seed
        treffer += lp
    assert 0 < treffer < 200


def test_beispiel_von_brown_u_a_werte_eins_und_zwei():
    """Im Text genannt (Brown, Schneider, Vodrahalli, Theorem 5): 2 x 3-Spiel mit V = 1 und Höchstwert 2 ohne externes Regret. Die
    zweite Zahl (mean-based höchstens 1) ist die Aussage des Aufsatzes und wird hier nicht geprüft."""
    u_opt = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 0.0]])
    u_lrn = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert A.stackelberg(u_opt, u_lrn)[0] == pytest.approx(1.0)
    zellen = [(i, j) for i in range(2) for j in range(3)]
    res = scipy_optimize.linprog([-u_opt[i, j] for i, j in zellen], A_ub=[[u_lrn[i, k] - u_lrn[i, j] for i, j in zellen] for k in range(3)], b_ub=[0] * 3,
                                 A_eq=[[1] * 6], b_eq=[1], bounds=[(0, 1)] * 6, method="highs")
    assert -res.fun == pytest.approx(2.0)
