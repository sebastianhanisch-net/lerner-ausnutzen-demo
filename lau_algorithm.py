"""Kern der Demo: das Beispielspiel, zwei Lernverfahren, Regret, Stackelberg-Wert.

Der **Optimierer** wählt die Zeile (Oben, Unten), der **Lerner** die Spalte (Links, Mitte, Rechts). Alle Rechnungen arbeiten mit
erwarteten Auszahlungen (volle Rückmeldung, keine gezogenen Züge), es gibt hier keinen Zufall. Ein Plan des Optimierers ist die Folge
`p_oben[t]`: die Wahrscheinlichkeit für die Zeile Oben in Runde t.

Spiel nach Deng, Schneider und Sivan (arXiv 1909.13861v2, Tabelle 1). Dort steht statt des festen ε der Wert √γ, der mit dem Horizont
schrumpft; das feste ε ist eine Abwandlung dieser Demo."""

import math
from dataclasses import dataclass

import numpy as np

ZEILEN = ("Oben", "Unten")
SPALTEN = ("Links", "Mitte", "Rechts")
LERNER = ("hedge", "swap")


def spiel(eps: float) -> tuple[np.ndarray, np.ndarray]:
    """(Auszahlungen des Optimierers, Auszahlungen des Lerners), je 2 x 3."""
    u_opt = np.array([[0.0, -2.0, -2.0], [0.0, -2.0, 2.0]])
    u_lrn = np.array([[eps, -1.0, 0.0], [-1.0, 1.0, 0.0]])
    return u_opt, u_lrn


# --- Plan des Optimierers -------------------------------------------------------------------------------------------------------------------


def runden_oben(alpha: float, T: int) -> int:
    """Zahl der Runden mit Oben: alpha * T, kaufmännisch gerundet."""
    return int(math.floor(alpha * T + 0.5))


def zwei_phasen(alpha: float, T: int, p1: float = 1.0, p2: float = 0.0) -> np.ndarray:
    """Erst `runden_oben` Runden mit Wahrscheinlichkeit p1 für Oben, danach p2. Standard: erst immer Oben, dann immer Unten."""
    p = np.full(T, p2, dtype=float)
    p[: runden_oben(alpha, T)] = p1
    return p


def rundengewinne(u: np.ndarray, p_oben: np.ndarray) -> np.ndarray:
    """(T, 3): erwartete Auszahlung je Runde und Spalte bei der Zeilenmischung des Optimierers."""
    return np.outer(p_oben, u[0]) + np.outer(1.0 - p_oben, u[1])


# --- Lerner -------------------------------------------------------------------------------------------------------------------------------


def schrittweite(T: int) -> float:
    """eta = Wurzel(ln 3 / T)."""
    return math.sqrt(math.log(3) / T)


def softmax_zeilen(x: np.ndarray) -> np.ndarray:
    w = np.exp(x - x.max(axis=-1, keepdims=True))
    return w / w.sum(axis=-1, keepdims=True)


def hedge(u_lrn: np.ndarray, p_oben: np.ndarray, eta: float) -> np.ndarray:
    """(T, 3): Gewichte des Lerners vor jeder Runde. Gewicht einer Spalte proportional zu exp(eta * aufsummierter Gewinn)."""
    g = rundengewinne(u_lrn, p_oben)
    vorher = np.vstack([np.zeros(3), np.cumsum(g, axis=0)[:-1]])
    return softmax_zeilen(eta * vorher)


def _logsumexp3(a: float, b: float, c: float) -> float:
    m = max(a, b, c)
    return m + math.log(math.exp(a - m) + math.exp(b - m) + math.exp(c - m))


def stationaer3_log(l: list) -> tuple[float, float, float]:
    """Stationäre Verteilung einer Markowkette mit 3 Zuständen aus den **Logarithmen** der Übergangswahrscheinlichkeiten `l[i][j]`
    (Zeile i = Verteilung der Kopie i). Spannbaum-Formel: pi_0 proportional zu q10 q20 + q12 q20 + q21 q10, zyklisch entsprechend.
    Im Logarithmus gerechnet, damit sehr kleine Wahrscheinlichkeiten nicht zu 0 werden."""
    a = _logsumexp3(l[1][0] + l[2][0], l[1][2] + l[2][0], l[2][1] + l[1][0])
    b = _logsumexp3(l[0][1] + l[2][1], l[2][0] + l[0][1], l[0][2] + l[2][1])
    c = _logsumexp3(l[0][2] + l[1][2], l[1][0] + l[0][2], l[0][1] + l[1][2])
    s = _logsumexp3(a, b, c)
    return math.exp(a - s), math.exp(b - s), math.exp(c - s)


def blum_mansour(u_lrn: np.ndarray, p_oben: np.ndarray, eta: float) -> np.ndarray:
    """(T, 3): Lerner ohne Swap-Regret nach Blum und Mansour (JMLR 8, 2007, Abschnitt 3).

    Je Spalte i eine Hedge-Kopie; ihre Verteilungen sind die Zeilen einer Matrix Q. Gespielt wird die Verteilung y mit y = y Q.
    Danach bekommt Kopie i die Gewinne der Runde, gewichtet mit y_i."""
    g = rundengewinne(u_lrn, p_oben).tolist()
    w = [[0.0, 0.0, 0.0] for _ in range(3)]  # aufsummierte, gewichtete Gewinne je Kopie
    y_alle = np.empty((len(g), 3))
    for t, runde in enumerate(g):
        lq = []
        for zeile in w:
            a, b, c = eta * zeile[0], eta * zeile[1], eta * zeile[2]
            s = _logsumexp3(a, b, c)
            lq.append((a - s, b - s, c - s))
        y = stationaer3_log(lq)
        y_alle[t] = y
        for i in range(3):
            yi, zeile = y[i], w[i]
            zeile[0] += yi * runde[0]
            zeile[1] += yi * runde[1]
            zeile[2] += yi * runde[2]
    return y_alle


def folge_dem_fuehrenden(u_opt: np.ndarray, u_lrn: np.ndarray, p_oben: np.ndarray) -> np.ndarray:
    """(T, 3): Grenzfall "spiele die bisher beste Spalte" (Gleichstand zugunsten des Optimierers). Kein No-Regret-Verfahren; nur
    zum Prüfen der Grenzformel `grenzwert_fuehrender`."""
    g = rundengewinne(u_lrn, p_oben)
    o = rundengewinne(u_opt, p_oben)
    y = np.zeros((len(g), 3))
    s = np.zeros(3)
    for t in range(len(g)):
        kandidaten = [j for j in range(3) if s[j] >= s.max() - 1e-9]
        y[t, max(kandidaten, key=lambda j: o[t, j])] = 1.0
        s += g[t]
    return y


def lerne(lerner: str, u_lrn: np.ndarray, p_oben: np.ndarray, eta: float) -> np.ndarray:
    if lerner == "hedge":
        return hedge(u_lrn, p_oben, eta)
    if lerner == "swap":
        return blum_mansour(u_lrn, p_oben, eta)
    raise ValueError(lerner)


# --- Auswertung eines Laufs ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Lauf:
    y: np.ndarray        # (T, 3) Verteilung des Lerners
    p_oben: np.ndarray   # (T,) Plan des Optimierers
    opt: np.ndarray      # (T,) erwarteter Gewinn des Optimierers je Runde
    lern: np.ndarray     # (T,) erwarteter Gewinn des Lerners je Runde
    gewinne: np.ndarray  # (T, 3) was jede Spalte dem Lerner in der Runde gebracht hätte

    @property
    def T(self) -> int:
        return len(self.opt)


def simuliere(u_opt: np.ndarray, u_lrn: np.ndarray, p_oben: np.ndarray, lerner: str, eta: float) -> Lauf:
    y = lerne(lerner, u_lrn, p_oben, eta)
    o = rundengewinne(u_opt, p_oben)
    g = rundengewinne(u_lrn, p_oben)
    return Lauf(y, p_oben, (y * o).sum(axis=1), (y * g).sum(axis=1), g)


def externes_regret(lauf: Lauf) -> float:
    """Je Runde: beste feste Spalte im Rückblick minus das, was der Lerner bekommen hat. Kann negativ sein."""
    return float(lauf.gewinne.sum(axis=0).max() - lauf.lern.sum()) / lauf.T


def swap_regret(lauf: Lauf) -> float:
    """Je Runde: Zuwachs, wenn der Lerner für jede Spalte j nachträglich die beste Ersatzspalte hätte nehmen dürfen. Nie negativ."""
    m = lauf.y.T @ lauf.gewinne                 # m[j][k] = Summe über t von y_tj * Gewinn der Spalte k
    return float((m.max(axis=1) - np.diag(m)).sum()) / lauf.T


# --- Stackelberg-Wert und Grenzwerte ------------------------------------------------------------------------------------------------------


def stackelberg(u_opt: np.ndarray, u_lrn: np.ndarray, tol: float = 1e-9) -> tuple[float, float]:
    """(V, p_oben): Wert und Mischung der besten festen Ansage gegen einen bestmöglich antwortenden Lerner (Gleichstand zugunsten
    des Optimierers). Bei 2 Zeilen liegt das Optimum an einem Rand oder an einem Punkt, an dem zwei Spalten für den Lerner gleich gut sind."""
    kandidaten = [0.0, 1.0]
    for j in range(u_lrn.shape[1]):
        for k in range(j + 1, u_lrn.shape[1]):
            steigung = (u_lrn[0, j] - u_lrn[1, j]) - (u_lrn[0, k] - u_lrn[1, k])
            if abs(steigung) > 1e-15:
                p = (u_lrn[1, k] - u_lrn[1, j]) / steigung
                if 0.0 <= p <= 1.0:
                    kandidaten.append(float(p))
    beste, wo = -math.inf, 0.0
    for p in kandidaten:
        antwort = p * u_lrn[0] + (1 - p) * u_lrn[1]
        wert = p * u_opt[0] + (1 - p) * u_opt[1]
        v = float(wert[antwort >= antwort.max() - tol].max())
        if v > beste + tol:
            beste, wo = v, p
    return beste, wo


def grenzwert_fuehrender(alpha: float, eps: float) -> float:
    """Gewinn je Runde des Plans "erst Anteil alpha Oben, dann Unten" für sehr lange Spiele, wenn der Lerner stets die bisher beste
    Spalte spielt (eigene Rechnung dieser Demo): 2 alpha (3 - eps) - 2 für alpha <= 1/2, sonst 2 (1 - alpha (1 + eps)), nie unter 0."""
    if alpha <= 0.5:
        return 2.0 * alpha * (3.0 - eps) - 2.0
    return max(0.0, 2.0 * (1.0 - alpha * (1.0 + eps)))


def schranke_no_regret(eps: float) -> float:
    """Höchstwert gegen irgendein Verfahren ohne externes Regret in diesem Spiel: 2 (1 + eps) / (2 + eps) (lineares Programm nach
    Brown, Schneider und Vodrahalli, Theorem 4; die geschlossene Form wird im Orakel-Test gegen scipy geprüft)."""
    return 2.0 * (1.0 + eps) / (2.0 + eps)
