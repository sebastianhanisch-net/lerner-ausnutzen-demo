"""Kennzahlen, Verdikte (reine Funktionen) und die vorgerechneten Tabellen."""

import json
from dataclasses import dataclass
from pathlib import Path

import lau_algorithm as A
import lau_constants as C
import lau_experiments as E

TABELLEN = Path(__file__).resolve().parent / "data" / "lau_tabellen.json"


def de(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma; eine auf null gerundete negative Zahl ohne Minuszeichen."""
    s = f"{x:.{stellen}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace(".", ",")


def ganz(n: int) -> str:
    """Ganze Zahl mit Tausenderpunkt."""
    return f"{n:,}".replace(",", ".")


@dataclass(frozen=True)
class Settings:
    lerner: str = C.DEFAULT_LERNER
    T: int = C.DEFAULT_T
    alpha: int = C.DEFAULT_ALPHA     # Anteil der Runden mit Oben, in Prozent
    eps: float = C.DEFAULT_EPS


@dataclass(frozen=True)
class Analyse:
    settings: Settings
    lauf: A.Lauf
    k: int              # Runden mit Oben
    V: float
    opt: float          # Gewinn des Optimierers je Runde
    lern: float         # Gewinn des Lerners je Runde
    regret: float       # externes Regret je Runde
    swap: float         # Swap-Regret je Runde


def analyse(s: Settings) -> Analyse:
    u_opt, u_lrn = A.spiel(s.eps)
    alpha = s.alpha / 100
    lauf = A.simuliere(u_opt, u_lrn, A.zwei_phasen(alpha, s.T), s.lerner, A.schrittweite(s.T))
    v, _ = A.stackelberg(u_opt, u_lrn)
    return Analyse(s, lauf, A.runden_oben(alpha, s.T), v, float(lauf.opt.mean()), float(lauf.lern.mean()), A.externes_regret(lauf), A.swap_regret(lauf))


def _gegen_v(opt: float) -> str:
    return f"kaum mehr als V = 0 (höchstens {de(C.GEWINN_SCHWELLE)})" if opt > 0 else "nicht mehr als V = 0"


def verdict_haupt(lerner: str, opt: float, lern: float, regret: float, swap: float) -> tuple[str, str]:
    """Verdikt der Kernfrage als (Art, Text); die App ruft st.<Art>(Text). V ist in diesem Spiel 0."""
    if opt > C.GEWINN_SCHWELLE:
        return "warning", (
            f"Der Optimierer holt **{de(opt)} je Runde**. Mit einer festen Ansage gegen einen passend antwortenden Lerner sind höchstens V = 0 zu holen. "
            f"Der Lerner bereut dabei je Runde {de(regret, 3)} (externes Regret), sein Swap-Regret ist {de(swap)}. "
            f"Er selbst liegt bei {de(lern, 3)} je Runde; bei der Ansage halb Oben, halb Unten bekäme er 0."
        )
    if lerner == "swap":
        return "success", (
            f"Gegen diesen Lerner bringt der Plan **{de(opt)} je Runde**, also {_gegen_v(opt)}. Sein Swap-Regret liegt bei {de(swap, 3)} je Runde."
        )
    return "info", f"Mit dieser Einstellung bringt der Plan **{de(opt)} je Runde**, also {_gegen_v(opt)}."


def lade_tabellen() -> dict:
    return json.loads(TABELLEN.read_text(encoding="utf-8"))


def reihe(zeilen: list[dict], **filter_) -> list[dict]:
    return [z for z in zeilen if all(z[k] == v for k, v in filter_.items())]


def verdict_exp1(zeilen: list[dict]) -> tuple[str, str]:
    h1 = reihe(zeilen, lerner="hedge", eps=0.1)
    h2 = reihe(zeilen, lerner="hedge", eps=0.01)
    swap = reihe(zeilen, lerner="swap")
    kleiner = sum(b["opt"] < a["opt"] for a, b in zip(h1, h2))
    unter = sum(z["opt"] < 0 for z in swap)
    return "info", (
        f"Gegen Hedge steigt der Gewinn mit der Länge: bei ε = 0,1 von {de(h1[0]['opt'])} je Runde (T = {ganz(h1[0]['T'])}) auf {de(h1[-1]['opt'])} "
        f"(T = {ganz(h1[-1]['T'])}), der Grenzwert ist 1 − ε = 0,90. Bei ε = 0,01 ist der Grenzwert höher (0,99), gemessen liegt der Gewinn aber in "
        f"{kleiner} von {len(h2)} Längen unter dem bei ε = 0,1. Gegen den Lerner ohne Swap-Regret liegt der Plan in {unter} von {len(swap)} Fällen unter V = 0."
    )


def verdict_exp2(zeilen: list[dict]) -> tuple[str, str]:
    h = reihe(zeilen, lerner="hedge")
    s = reihe(zeilen, lerner="swap")
    best = max(h, key=lambda z: z["opt"])
    ueber_h = sum(z["opt"] > C.GEWINN_SCHWELLE for z in h)
    ueber_s = sum(z["opt"] > C.GEWINN_SCHWELLE for z in s)
    return "info", (
        f"Gegen Hedge ist {best['alpha']} % der beste gemessene Umschaltpunkt ({de(best['opt'])} je Runde). "
        f"Über V + 0,01 liegen {ueber_h} von {len(h)} Umschaltpunkten; gegen den Lerner ohne Swap-Regret sind es {ueber_s} von {len(s)}."
    )


def zaehlungen(exp3: dict) -> dict:
    return {name: E.zaehle_reihe(zeilen) for name, zeilen in exp3.items()}


def bleibende_seeds(treffer: list[dict], lerner: str) -> list[int]:
    """Zufalls-Seeds, in denen ein Treffer-Plan bei der längsten gerechneten Länge noch über V + 0,01 liegt."""
    lang = max(r["T"] for r in treffer)
    return sorted({r["seed"] for r in treffer if r["T"] == lang and r[lerner] > C.GEWINN_SCHWELLE})


def _spiele(seeds: list[int]) -> str:
    if not seeds:
        return "kein Spiel"
    if len(seeds) == 1:
        return f"nur das Spiel mit Zufalls-Seed {seeds[0]}"
    return "die Spiele mit den Zufalls-Seeds " + ", ".join(map(str, seeds))


def verdict_exp3(exp3: dict, treffer: list[dict]) -> tuple[str, str]:
    z = zaehlungen(exp3)
    h, s, l, sch = z["hedge"], z["swap"], z["hedge_lang"], z["hedge_schnell"]
    n = h["anzahl"]
    text = (
        f"**Dauerhaft lohnt sich der Wechsel in diesen Zufallsspielen selten.** Gegen Hedge liegt der beste Wechselplan bei T = 1.000 in {h['ueber_001']} von {n} "
        f"Spielen über V + 0,01; in {h['fest_001']} davon schafft das schon eine feste Ansage, weil der Lerner sich nur langsam anpasst. Allein durch den Wechsel "
        f"gelingt es in {h['nur_wechsel_001']} von {n} Spielen (bei T = 10.000 in {l['nur_wechsel_001']}, gegen die schnellere Fassung von Hedge in {sch['nur_wechsel_001']}). "
    )
    if treffer:
        lang = ganz(max(r["T"] for r in treffer))
        text += f"Lässt man diese Pläne bei T = {lang} laufen, bleibt {_spiele(bleibende_seeds(treffer, 'hedge'))} über V + 0,01. "
    text += (
        f"Auch gegen den Lerner ohne Swap-Regret liegt der beste Wechselplan bei T = 1.000 in {s['ueber_001']} Spielen über V + 0,01: "
        f"Bei so kurzen Spielen ist das möglich, Theorem 7 gilt erst im Grenzwert."
    )
    return "info", text
