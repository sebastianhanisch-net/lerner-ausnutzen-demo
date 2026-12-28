"""Messreihen der drei Experimente. Gerechnet von `tools/make_tables.py`, gelesen aus `data/lau_tabellen.json`; `tests/test_claims.py`
rechnet Proben nach.

Experiment 3 sucht je Zufallsspiel 2 x 3 den besten Zwei-Phasen-Plan eines Rasters: erst ein Anteil alpha der Runden mit der
Wahrscheinlichkeit p1 für Zeile 0, dann p2 (21 x 21 x 19 = 8379 Pläne). Dafür gibt es eine Fassung beider Lerner, die alle Pläne
zugleich rechnet (`raster_gewinne`)."""

import numpy as np

import lau_algorithm as A
from lau_rng import SplitMix64

P_RASTER = tuple(i / 20 for i in range(21))
ALPHA_RASTER = tuple(i / 20 for i in range(1, 20))
T_STUFEN = (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000)
EPS_EXP1 = (0.1, 0.01)
T_EXP2 = 10000
EPS_EXP2 = 0.1
ALPHA_EXP2 = tuple(range(5, 100, 5))       # in Prozent
SPIELE = 200                               # Zufalls-Seeds 0 bis 199
# Reihe: (Lerner, T, Faktor der Schrittweite). Faktor None: eta = Wurzel(ln 3 / T) wie im Rest der Demo; sonst eta = Faktor / Wurzel(T).
REIHEN_EXP3 = {
    "hedge": ("hedge", 1000, None),
    "hedge_schnell": ("hedge", 1000, 30.0),
    "swap": ("swap", 1000, None),
    "hedge_lang": ("hedge", 10000, None),
}
T_TREFFER = (1000, 10000, 100000)
SCHWELLEN = (0.01, 0.05)


def _zellen_seed(*teile: int) -> int:
    g = SplitMix64(1)
    for t in teile:
        g = SplitMix64(g.next_u64() ^ t)
    return g.next_u64()


def zufallsspiel(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Zufallsspiel 2 x 3: alle zwölf Auszahlungen unabhängig gleichverteilt in [0, 1) (SplitMix64)."""
    g = SplitMix64(_zellen_seed(seed, 23))
    u_opt = np.array([[g.random() for _ in range(3)] for _ in range(2)])
    u_lrn = np.array([[g.random() for _ in range(3)] for _ in range(2)])
    return u_opt, u_lrn


def dominierte_spalte(u_lrn: np.ndarray, tol: float = 1e-12) -> bool:
    """Hat der Lerner eine schwach dominierte Spalte (auch durch eine Mischung der beiden anderen)?"""
    for j in range(3):
        k, l = [i for i in range(3) if i != j]
        lo, hi = 0.0, 1.0           # Anteil x der Spalte k in der Mischung
        moeglich = True
        for z in range(2):
            steig = u_lrn[z, k] - u_lrn[z, l]
            rest = u_lrn[z, j] - u_lrn[z, l]        # verlangt: x * steig >= rest
            if abs(steig) <= tol:
                if rest > tol:
                    moeglich = False
            elif steig > 0:
                lo = max(lo, rest / steig)
            else:
                hi = min(hi, rest / steig)
        if moeglich and lo <= hi + tol:
            for x in (lo, min(hi, 1.0)):
                mix = x * u_lrn[:, k] + (1 - x) * u_lrn[:, l]
                if np.all(mix >= u_lrn[:, j] - 1e-9) and np.any(mix > u_lrn[:, j] + 1e-9):
                    return True
    return False


def plaene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p1, p2, alpha), je 8379 Einträge."""
    p1, p2, a = np.meshgrid(P_RASTER, P_RASTER, ALPHA_RASTER, indexing="ij")
    return p1.ravel(), p2.ravel(), a.ravel()


def raster_gewinne(u_opt, u_lrn, T: int, lerner: str, p1, p2, alpha, eta: float | None = None) -> np.ndarray:
    """Gewinn des Optimierers je Runde für alle übergebenen Pläne zugleich (dieselben Lernregeln wie in `lau_algorithm`).

    Die erste Phase ist für alle Pläne mit demselben p1 gleich und wird nur einmal gerechnet."""
    eta = A.schrittweite(T) if eta is None else eta
    k = np.floor(np.asarray(alpha) * T + 0.5).astype(np.int64)
    p1w, i1 = np.unique(p1, return_inverse=True)
    p2w, i2 = np.unique(p2, return_inverse=True)
    o1 = np.outer(p1w, u_opt[0]) + np.outer(1 - p1w, u_opt[1])
    o2 = np.outer(p2w, u_opt[0]) + np.outer(1 - p2w, u_opt[1])
    g1 = np.outer(p1w, u_lrn[0]) + np.outer(1 - p1w, u_lrn[1])
    g2 = np.outer(p2w, u_lrn[0]) + np.outer(1 - p2w, u_lrn[1])
    if lerner == "hedge":
        return _raster_hedge(T, eta, k, i1, i2, o1, o2, g1, g2) / T
    if lerner == "swap":
        return _raster_swap(T, eta, k, i1, i2, o1, o2, g1, g2) / T
    raise ValueError(lerner)


def _raster_hedge(T, eta, k, i1, i2, o1, o2, g1, g2) -> np.ndarray:
    """Hedge: Der Stand des Lerners hängt nur von der Zahl der gespielten Runden je Phase ab."""
    t = np.arange(T, dtype=float)
    erste = np.zeros((len(g1), T + 1))  # Summe der Gewinne der ersten Phase nach t Runden, je p1
    for a in range(len(g1)):
        y = A.softmax_zeilen(eta * np.outer(t, g1[a]))
        erste[a, 1:] = np.cumsum(y @ o1[a])
    summe = erste[i1, k]
    block = 1024
    s = np.arange(T, dtype=float)
    for kk in np.unique(k):
        rest = T - kk
        for b in range(len(g2)):
            wahl = np.nonzero((k == kk) & (i2 == b))[0]
            if len(wahl) == 0 or rest <= 0:
                continue
            start = eta * kk * g1[i1[wahl]].T          # (3, Pläne): Stand beim Umschalten
            steig = eta * g2[b]
            teil = np.zeros(len(wahl))
            for von in range(0, rest, block):          # in Blöcken, damit die Felder klein bleiben
                lauf = s[von:min(von + block, rest), None]
                x0 = start[0] + steig[0] * lauf
                x1 = start[1] + steig[1] * lauf
                x2 = start[2] + steig[2] * lauf
                m = np.maximum(x0, x1)
                np.maximum(m, x2, out=m)
                x0 -= m
                x1 -= m
                x2 -= m
                np.exp(x0, out=x0)
                np.exp(x1, out=x1)
                np.exp(x2, out=x2)
                m = x0 + x1
                m += x2
                x0 *= o2[b, 0]
                x1 *= o2[b, 1]
                x2 *= o2[b, 2]
                x0 += x1
                x0 += x2
                x0 /= m
                teil += x0.sum(axis=0)
            summe[wahl] += teil
    return summe


def _schritt_swap(w, eta, o, g) -> np.ndarray:
    """Eine Runde Blum-Mansour für viele Pläne: w (3, 3, n) wird fortgeschrieben, zurück kommt der Gewinn des Optimierers (n,).

    Spannbaum-Formel ohne Division durch die Zeilensummen (alle Terme mit dem Produkt der drei Summen erweitert). Ohne Logarithmus:
    in den Zufallsspielen ist eta * T * 1 <= 110, die Potenzen bleiben weit innerhalb der Gleitkommazahlen."""
    e = np.exp(eta * w)
    y0 = (e[0, 0] + e[0, 1] + e[0, 2]) * (e[2, 0] * (e[1, 0] + e[1, 2]) + e[2, 1] * e[1, 0])
    y1 = (e[1, 0] + e[1, 1] + e[1, 2]) * (e[0, 1] * (e[2, 1] + e[2, 0]) + e[0, 2] * e[2, 1])
    y2 = (e[2, 0] + e[2, 1] + e[2, 2]) * (e[0, 2] * (e[1, 2] + e[1, 0]) + e[1, 2] * e[0, 1])
    s = y0 + y1 + y2
    y0 /= s
    y1 /= s
    y2 /= s
    for i, y in enumerate((y0, y1, y2)):
        w[i] += y * g
    return y0 * o[0] + y1 * o[1] + y2 * o[2]


def _raster_swap(T, eta, k, i1, i2, o1, o2, g1, g2) -> np.ndarray:
    if eta * T > 200:
        raise ValueError("eta * T zu groß für die Fassung ohne Logarithmus")
    # Phase 1: je p1 einmal, Stand und Summe an jedem benötigten Umschaltpunkt merken
    punkte = np.unique(k)
    w1 = np.zeros((3, 3, len(g1)))
    summe1 = np.zeros(len(g1))
    stand = np.zeros((len(punkte), 3, 3, len(g1)))
    summen = np.zeros((len(punkte), len(g1)))
    o, g = o1.T.copy(), g1.T.copy()
    t = 0
    for j, kk in enumerate(punkte):
        while t < kk:
            summe1 += _schritt_swap(w1, eta, o, g)
            t += 1
        stand[j], summen[j] = w1, summe1
    j = np.searchsorted(punkte, k)
    # Phase 2: alle Pläne zugleich, die längsten zuerst; fertige fallen hinten weg
    laenge = T - k
    ordnung = np.argsort(-laenge, kind="stable")
    w = np.ascontiguousarray(stand[j[ordnung], :, :, i1[ordnung]].transpose(1, 2, 0))
    summe = summen[j[ordnung], i1[ordnung]].copy()
    o, g = np.ascontiguousarray(o2[i2[ordnung]].T), np.ascontiguousarray(g2[i2[ordnung]].T)
    absteigend = -laenge[ordnung]
    for s in range(int(laenge.max())):
        n = int(np.searchsorted(absteigend, -s, side="left"))     # Pläne mit Länge > s
        summe[:n] += _schritt_swap(w[:, :, :n], eta, o[:, :n], g[:, :n])
    aus = np.empty_like(summe)
    aus[ordnung] = summe
    return aus


# --- Experiment 1 und 2 -------------------------------------------------------------------------------------------------------------------


def lauf_kennzahlen(lerner: str, T: int, alpha_pct: int, eps: float) -> dict:
    u_opt, u_lrn = A.spiel(eps)
    lauf = A.simuliere(u_opt, u_lrn, A.zwei_phasen(alpha_pct / 100, T), lerner, A.schrittweite(T))
    return {
        "lerner": lerner, "T": T, "alpha": alpha_pct, "eps": eps,
        "opt": float(lauf.opt.mean()), "lern": float(lauf.lern.mean()),
        "regret": A.externes_regret(lauf), "swap": A.swap_regret(lauf),
    }


def experiment1() -> list[dict]:
    return [lauf_kennzahlen(lerner, T, 50, eps) for lerner in A.LERNER for eps in EPS_EXP1 for T in T_STUFEN]


def experiment2() -> list[dict]:
    return [lauf_kennzahlen(lerner, T_EXP2, a, EPS_EXP2) for lerner in A.LERNER for a in ALPHA_EXP2]


# --- Experiment 3 -------------------------------------------------------------------------------------------------------------------------


def eta_fuer(T: int, faktor: float | None) -> float:
    return A.schrittweite(T) if faktor is None else faktor / T ** 0.5


def bester_plan(seed: int, T: int, lerner: str, eta: float | None = None) -> dict:
    """Bester Plan des Rasters im Zufallsspiel `seed` und bester **fester** Plan (p1 = p2) desselben Rasters, je Abstand zu V."""
    u_opt, u_lrn = zufallsspiel(seed)
    v, _ = A.stackelberg(u_opt, u_lrn)
    p1, p2, al = plaene()
    g = raster_gewinne(u_opt, u_lrn, T, lerner, p1, p2, al, eta)
    i = int(np.argmax(g))
    fest = p1 == p2
    j = int(np.flatnonzero(fest)[np.argmax(g[fest])])
    return {"seed": seed, "V": float(v), "ueber": float(g[i] - v), "p1": float(p1[i]), "p2": float(p2[i]), "alpha": float(al[i]),
            "ueber_fest": float(g[j] - v), "p_fest": float(p1[j])}


def plan_gewinn(seed: int, p1: float, p2: float, alpha: float, T: int, lerner: str, eta: float | None = None) -> float:
    """Abstand zu V eines einzelnen Plans, gerechnet mit den Funktionen aus `lau_algorithm`."""
    u_opt, u_lrn = zufallsspiel(seed)
    v, _ = A.stackelberg(u_opt, u_lrn)
    lauf = A.simuliere(u_opt, u_lrn, A.zwei_phasen(alpha, T, p1, p2), lerner, A.schrittweite(T) if eta is None else eta)
    return float(lauf.opt.mean() - v)


def nur_mit_wechsel(zeile: dict, schwelle: float) -> bool:
    """Der Wechselplan liegt über V + Schwelle, keine feste Ansage des Rasters schafft das."""
    return zeile["ueber"] > schwelle and zeile["ueber_fest"] <= schwelle


def zaehle_reihe(zeilen: list[dict]) -> dict:
    wechsel = np.array([z["ueber"] for z in zeilen])
    fest = np.array([z["ueber_fest"] for z in zeilen])
    aus = {"anzahl": len(zeilen), "median": float(np.median(wechsel)), "max": float(wechsel.max()), "max_fest": float(fest.max())}
    for name, s in zip(("001", "005"), SCHWELLEN):
        aus["ueber_" + name] = int((wechsel > s).sum())
        aus["fest_" + name] = int((fest > s).sum())
        aus["nur_wechsel_" + name] = sum(nur_mit_wechsel(z, s) for z in zeilen)
    return aus


def treffer_seeds(exp3: dict) -> list[tuple[str, int]]:
    """(Reihe, Seed) für jedes Spiel, in dem gegen Hedge erst der Wechsel über V + 0,01 bringt."""
    return [(name, z["seed"]) for name, zeilen in exp3.items() if REIHEN_EXP3[name][0] == "hedge"
            for z in zeilen if nur_mit_wechsel(z, SCHWELLEN[0])]


def treffer_verlauf(exp3: dict, quick: bool = False) -> list[dict]:
    """Denselben Wechselplan in jedem Treffer-Spiel gegen Hedge und den Lerner ohne Swap-Regret, bei längeren Spielen."""
    aus = []
    for name, seed in treffer_seeds(exp3):
        _, _, faktor = REIHEN_EXP3[name]
        z = exp3[name][seed]
        for T in T_TREFFER:
            if quick and T > 1000:
                continue
            eta = eta_fuer(T, faktor)
            aus.append({"reihe": name, "seed": seed, "T": T,
                        **{lerner: plan_gewinn(seed, z["p1"], z["p2"], z["alpha"], T, lerner, eta) for lerner in A.LERNER}})
    return aus
