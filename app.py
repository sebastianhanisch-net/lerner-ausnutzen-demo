"""Einen Lerner ausnutzen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zwei spielen viele Runden ein kleines Spiel. Der Lerner wählt nach einem Regret-Verfahren, der Optimierer kennt das Verfahren und
dessen Auszahlungen und spielt erst die eine, dann die andere Zeile. Die Demo rechnet, was er damit holt (Beispielspiel nach Deng,
Schneider und Sivan), gegen Hedge und gegen den Lerner ohne Swap-Regret von Blum und Mansour, und misst drei Fragen nach.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import lau_algorithm as A
import lau_constants as C
import lau_evaluation as ev
from lau_layout import dunkles_design, kopf_css
from lau_pdf_export import bericht
from lau_presets import init_session_state_defaults, load_permalink_settings, sidebar_presets, sync_query_params
from lau_visualization import build_exp1, build_exp2, build_haupt

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Einen Lerner ausnutzen – Sebastian Hanisch", layout="wide")

de = ev.de
ganz = ev.ganz


@st.cache_data(show_spinner="Spiel wird gerechnet ...", max_entries=40)
def _analyse(settings):
    return ev.analyse(settings)


@st.cache_data(show_spinner=False)
def _tabellen():
    return ev.lade_tabellen()


def _show(verdict):
    art, text = verdict
    getattr(st, art)(text)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in lau_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎣 Einen Lerner ausnutzen")
st.markdown(
    """
**Zwei spielen viele Runden dasselbe kleine Spiel.** Der **Lerner** richtet seine Wahl danach aus, was ihm bisher wie viel gebracht hätte. Der **Optimierer** weiß das: Er kennt die Auszahlungen des Lerners, sein Verfahren und die Zahl der Runden.
**Was holt er heraus, verglichen mit der besten festen Ansage?** Weiter unten: drei Experimente (🔬), **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert das Spiel", expanded=True):
    st.markdown(
        r"""
Jede Runde wählt der Optimierer eine **Zeile** und der Lerner gleichzeitig eine **Spalte**. In jeder Zelle steht zuerst, was der Optimierer bekommt, dann, was der Lerner bekommt. **ε** (Regler, Standard 0,1) ist eine kleine Zahl.

| | Links | Mitte | Rechts |
|---|---|---|---|
| **Oben** | 0 und ε | −2 und −1 | −2 und 0 |
| **Unten** | 0 und −1 | −2 und 1 | 2 und 0 |

* **Beste feste Ansage (V = 0):** Sagt der Optimierer vorab eine Mischung der Zeilen an und antwortet der Lerner darauf so gut wie möglich, holt der Optimierer höchstens 0 je Runde.
* **Der Plan:** erst ein Anteil der Runden **Oben**, danach nur noch **Unten** (Regler „Umschalten“). Der Optimierer schaut dabei nicht auf die Züge des Lerners.
* **Hedge:** Der Lerner wählt jede Spalte mit einem Gewicht, das exponentiell mit ihrem bisher aufsummierten Gewinn wächst.
* **Blum/Mansour:** Drei solche Verfahren, eines je Spalte, werden so verschaltet, dass der Lerner auf lange Sicht auch nachträgliches Ersetzen einzelner Spalten nicht bereut.
* **Externes Regret:** wie viel die beste **eine** Spalte im Rückblick mehr gebracht hätte, je Runde. **Swap-Regret:** wie viel er mehr hätte, wenn er für jede Spalte nachträglich eine Ersatzspalte hätte einsetzen dürfen (etwa: überall, wo er Rechts spielte, Mitte).

**Warum der Plan gegen Hedge wirkt** (Umschalten nach der Hälfte): In der ersten Phase gewinnt Links, der Lerner geht dorthin. Nach dem Umschalten verliert Links, und Mitte holt ihren Rückstand erst langsam auf. Dazwischen steht Rechts an der Spitze, und dort bekommt der Optimierer 2 je Runde.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    lerner = st.radio("Lerner", list(C.LERNER_NAMEN), format_func=C.LERNER_NAMEN.get, key="lerner_radio", help="Nach welchem Verfahren der Spalten-Spieler wählt.")
    T = st.select_slider("Runden T", options=list(C.T_STUFEN), format_func=ganz, key="T_slider", help="Länge des Spiels. Auch die Schrittweite des Lerners hängt daran: η = Wurzel(ln 3 / T).")
    alpha = st.slider("Umschalten: Anteil Oben (Prozent)", C.ALPHA_MIN, C.ALPHA_MAX, step=C.ALPHA_SCHRITT, key="alpha_slider", help="So viele Runden spielt der Optimierer Oben, danach Unten.")
    eps = st.select_slider("ε", options=list(C.EPS_STUFEN), format_func=lambda e: de(e, 2), key="eps_slider", help="Gewinn des Lerners für Links, solange der Optimierer Oben spielt.")

sync_query_params({"lerner_radio": lerner, "T_slider": T, "alpha_slider": alpha, "eps_slider": eps})

settings = ev.Settings(lerner, int(T), int(alpha), float(eps))
a = _analyse(settings)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Optimierer je Runde", de(a.opt), delta=f"{de(a.opt - a.V)} gegen V = 0", delta_color="off", help="Mittlerer erwarteter Gewinn des Optimierers über alle Runden.")
m2.metric("Lerner je Runde", de(a.lern), help="Mittlerer erwarteter Gewinn des Lerners über alle Runden.")
m3.metric("Externes Regret je Runde", de(a.regret, 3), help="Beste feste Spalte im Rückblick minus Gewinn des Lerners. Negativ heißt: Er war besser als jede feste Spalte.")
m4.metric("Swap-Regret je Runde", de(a.swap, 3), help="Zuwachs, wenn der Lerner für jede Spalte nachträglich die beste Ersatzspalte hätte nehmen dürfen.")
st.plotly_chart(build_haupt(a.lauf, a.k), width="stretch", key="haupt_chart")
st.caption(f"{ganz(a.k)} Runden Oben, dann {ganz(settings.T - a.k)} Runden Unten. Der Optimierer kennt die Auszahlungen des Lerners, sein Verfahren und T.")

stand = settings
if st.button("📄 PDF erstellen", key="pdf_knopf"):
    zeilen = [("Lerner", C.LERNER_NAMEN[settings.lerner]), ("Runden T", ganz(settings.T)), ("Anteil Oben", f"{settings.alpha} Prozent"), ("eps", de(settings.eps)),
              ("Optimierer je Runde", de(a.opt)), ("Lerner je Runde", de(a.lern)), ("Externes Regret je Runde", de(a.regret, 3)), ("Swap-Regret je Runde", de(a.swap, 3))]
    st.session_state["pdf"] = (bericht("Einen Lerner ausnutzen", zeilen, [ev.verdict_haupt(settings.lerner, a.opt, a.lern, a.regret, a.swap)[1]]), stand)
if st.session_state.get("pdf", (None, None))[1] == stand:
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="lerner-ausnutzen.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("## ❓ Kernfrage: Was holt ein Gegner heraus, der weiß, wie Sie lernen?")
_show(ev.verdict_haupt(settings.lerner, a.opt, a.lern, a.regret, a.swap))

st.markdown("---")

# --- Experimente ---------------------------------------------------------------------------------------------------------------------------

tab = _tabellen()

st.subheader("🔬 Experiment 1: Wie lang muss das Spiel sein?")
st.caption("Umschalten nach der Hälfte, ε = 0,1 und 0,01, T von 100 bis 100.000. Vorgerechnet.")
st.plotly_chart(build_exp1(tab["exp1"]), width="stretch", key="exp1_chart")
_show(ev.verdict_exp1(tab["exp1"]))

st.subheader("🔬 Experiment 2: Wann umschalten?")
st.caption("T = 10.000, ε = 0,1, Anteil Oben von 5 bis 95 Prozent. Die gestrichelte Linie ist eine Rechnung für sehr lange Spiele gegen einen Lerner, der stets die bisher beste Spalte spielt. Vorgerechnet.")
st.plotly_chart(build_exp2(tab["exp2"], 0.1), width="stretch", key="exp2_chart")
_show(ev.verdict_exp2(tab["exp2"]))

st.subheader("🔬 Experiment 3: Klappt das in beliebigen Spielen?")
st.caption(
    "200 Zufallsspiele mit 2 Zeilen und 3 Spalten (alle Auszahlungen gleichverteilt zwischen 0 und 1, Zufalls-Seeds 0 bis 199). Je Spiel wird der beste von 8.379 Zwei-Phasen-Plänen gesucht "
    "(Anteil Oben je Phase in 21 Stufen, 19 Umschaltpunkte), und zum Vergleich die beste feste Ansage darunter (in beiden Phasen derselbe Anteil). Vorgerechnet."
)
z = ev.zaehlungen(tab["exp3"])
namen = {"hedge": "Hedge, T = 1.000", "hedge_lang": "Hedge, T = 10.000", "hedge_schnell": "Hedge schneller (η = 30/√T), T = 1.000", "swap": "Blum/Mansour, T = 1.000"}
st.dataframe(
    [{"Lerner": namen[n], "Wechselplan über V + 0,01": z[n]["ueber_001"], "feste Ansage über V + 0,01": z[n]["fest_001"], "nur mit Wechsel über V + 0,01": z[n]["nur_wechsel_001"],
      "nur mit Wechsel über V + 0,05": z[n]["nur_wechsel_005"], "größter Abstand zu V": de(z[n]["max"], 3)} for n in namen],
    hide_index=True, width="stretch",
)
st.caption(
    "Zahlen von je 200 Spielen. „Feste Ansage über V“ ist möglich, weil der Lerner anfangs alle Spalten ähnlich oft spielt und sich erst mit der Zeit anpasst. "
    f"In {len(tab['exp3_dominiert'])} von 200 Spielen hat der Lerner eine Spalte, die nie besser ist als eine Mischung der beiden anderen; dann bleiben auf lange Sicht zwei Spalten, "
    "und mit zweien ist nichts über V zu holen (Theorem 8). Dass der Wechsel deshalb so selten hilft, ist eine Deutung, nicht gemessen."
)
_show(ev.verdict_exp3(tab["exp3"], tab["exp3_treffer"]))
if tab["exp3_treffer"]:
    with st.expander("Die Spiele, in denen gegen Hedge erst der Wechsel über V + 0,01 bringt: derselbe Plan bei längeren Spielen"):
        st.dataframe(
            [{"Reihe": namen[r["reihe"]], "Zufalls-Seed": r["seed"], "T": ganz(r["T"]), "Abstand zu V gegen Hedge": de(r["hedge"], 3), "gegen Blum/Mansour": de(r["swap"], 3)}
             for r in tab["exp3_treffer"]],
            hide_index=True, width="stretch",
        )
        st.caption("Der Plan ist je Spiel der beste der genannten Reihe; hier läuft er unverändert bei längeren Spielen, er wird nicht neu gesucht. In der schnellen Reihe ist η = 30/√T, sonst η = Wurzel(ln 3 / T).")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    f"""
| Annahme | Wenn sie nicht gilt |
|---|---|
| **Der Optimierer kennt die Auszahlungen des Lerners** | Er muss die gute Ansage erst lernen. Nach Brown, Schneider und Vodrahalli (Theorem 7) kann das in bestimmten Spielen exponentiell viele Runden brauchen. Hier nicht gemessen. |
| **Er kennt die Länge T** | Der Plan schaltet bei einem Anteil von T um; ohne T gibt es diesen Punkt nicht. Hier nicht untersucht. |
| **Der Lerner ist mean-based** (Spalten, die weit zurückliegen, spielt er kaum) | „Kein Regret heißt ausnutzbar“ ist falsch: Es gibt Verfahren ohne Regret, die anders reagieren. In einem 2 × 3-Spiel von Brown u. a. (Theorem 5) geht gegen mean-based Lerner nicht mehr als V = 1, gegen ein eigens gebautes No-Regret-Verfahren aber 2. |
| **Das Spiel passt** | Mehr als V gibt es nur in manchen Spielen. In Spielen mit konstanter Summe (Deng u. a., Theorem 5) und bei nur zwei Spalten des Lerners (Theorem 8) holt man gegen Lerner ohne externes Regret nicht dauerhaft mehr als V. |
| **Der Lerner hat keine private Information** | Kennt er einen eigenen Typ (etwa in Auktionen), reicht kleines Swap-Regret je Typ nicht immer als Schutz (Mansour u. a., Theorem 10). |
| **Der Plan ist der beste denkbare** | Nur zwei Phasen wurden gerechnet. Gegen ein eigens gebautes Verfahren ohne externes Regret wären in diesem Spiel bis zu {de(A.schranke_no_regret(float(eps)), 2)} je Runde möglich (lineares Programm nach Brown u. a., Theorem 4); der Plan kommt für sehr lange Spiele auf 1 − ε = {de(1 - float(eps), 2)}. |

Den besten Plan zu berechnen ist im Allgemeinen schwer: Gegen Hedge mit η = 1/T^(1−a) findet in Spielen mit bis zu T^b Aktionen (a, b feste positive Zahlen) kein Polynomialzeit-Verfahren eine fast optimale Folge reiner Züge, außer P = NP (Assos, Dagan und Rajaraman, Theorem 1.1). Die Aussage betrifft Spiele, deren Aktionszahl mit T wächst, nicht kleine Spiele wie dieses.
"""
)
st.caption(
    "Verwandt: [Regret lernen](https://sebastianhanisch-noregret-demo.streamlit.app/) und [korreliertes Gleichgewicht](https://sebastianhanisch-korreliert-demo.streamlit.app/) (Swap-Regret)."
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Rahmen.** Zwei Spieler, $T$ Runden. In Runde $t$ spielt der Optimierer Oben mit Wahrscheinlichkeit $p_t$, der Lerner die Spalte $j$ mit Wahrscheinlichkeit $y_{t,j}$. Gerechnet wird mit den erwarteten Auszahlungen.
Mit $u_O$, $u_L$ als 2 × 3-Tabellen (Zeile 0 = Oben) sind die Gewinne in Runde $t$ je Spalte
$o_{t,j} = p_t\,u_O(0,j) + (1-p_t)\,u_O(1,j)$ und $g_{t,j} = p_t\,u_L(0,j) + (1-p_t)\,u_L(1,j)$.

| Symbol | Bedeutung |
|---|---|
| $T$ | Zahl der Runden |
| $\alpha$ | Anteil der Runden mit Oben: $p_t = 1$ für die ersten $\alpha T$ Runden, danach $p_t = 0$ |
| $\eta$ | Schrittweite $\sqrt{\ln 3 / T}$ |
| $G_{t,j}$ | $\sum_{s<t} g_{s,j}$, aufsummierter Gewinn der Spalte $j$ vor Runde $t$ |
| $V$ | Stackelberg-Wert: $\max_{p} \max_{j \in B(p)} \; p\,u_O(0,j) + (1-p)\,u_O(1,j)$ |
| $B(p)$ | beste Spalten des Lerners gegen die Mischung $p$ |

**Hedge.** $y_{t,j} = e^{\eta G_{t,j}} / \sum_k e^{\eta G_{t,k}}$.

**Blum und Mansour.** Je Spalte $i$ eine Hedge-Kopie mit Verteilung $q_{t,i}$; gespielt wird $y_t$ mit $y_t = y_t Q_t$ (Zeilen von $Q_t$ sind die $q_{t,i}$). Kopie $i$ erhält den Gewinnvektor $y_{t,i}\, g_t$.
Für das Swap-Regret gilt: höchstens die Summe der externen Regrets der Kopien (Theorem 5).

**Regret je Runde.** Extern: $\frac1T\big(\max_k \sum_t g_{t,k} - \sum_t \sum_j y_{t,j} g_{t,j}\big)$. Swap: $\frac1T \sum_j \max_k \sum_t y_{t,j}\,(g_{t,k} - g_{t,j})$.

**Grenzfall** (eigene Rechnung dieser Demo): spielt der Lerner stets die bisher beste Spalte, so bringt der Plan für sehr lange Spiele je Runde $2\alpha(3-\varepsilon) - 2$ für $\alpha \le \tfrac12$ und $\max\{0,\; 2(1-\alpha(1+\varepsilon))\}$ für $\alpha \ge \tfrac12$.
Am größten ist das bei $\alpha = \tfrac12$: $1 - \varepsilon$.

**Sätze** (Deng, Schneider, Sivan, arXiv 1909.13861v2; zwei Spieler, endliches Spiel, Auszahlungen beschränkt, der Lerner hat keine schwach dominierte Aktion):
Gegen Lerner **ohne externes Regret** holt der Optimierer mindestens $(V-\delta)T - o(T)$ (Theorem 4, jedes $\delta > 0$). Gegen Lerner **ohne Swap-Regret** höchstens $VT + o(T)$ (Theorem 7).
Gegen **mean-based** Lerner gibt es Spiele, in denen er mindestens $V'T - o(T)$ mit $V' > V$ holt (Theorem 9). Das Spiel oben ist das dortige Beispiel, mit festem $\varepsilon$ statt $\sqrt{\gamma}$
und den Werten aus dessen Tabelle 1 (sie liegen in $[-2, 2]$; halbiert passen sie zum Modell des Aufsatzes mit Auszahlungen in $[-1, 1]$). Hedge mit $\eta = \sqrt{\ln K / T}$ ist mean-based (Braverman u. a., arXiv 1711.09176, Theorem D.1).

**Literatur.** Y. Deng, J. Schneider, B. Sivan: Strategizing against No-regret Learners (NeurIPS 2019; arXiv 1909.13861v2). M. Braverman, J. Mao, J. Schneider, M. Weinberg: Selling to a No-Regret Buyer (arXiv 1711.09176).
W. Brown, J. Schneider, K. Vodrahalli: Is Learning in Games Good for the Learners? (arXiv 2305.19496v2). A. Blum, Y. Mansour: Journal of Machine Learning Research 8 (2007), Abschnitt 3.
Y. Mansour, M. Mohri, J. Schneider, B. Sivan: Strategizing against Learners in Bayesian Games (arXiv 2205.08562). Assos, Dagan, Rajaraman (arXiv 2503.04202).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Spieltheorie: von Nash bis Myerson-Satterthwaite](https://sebastianhanisch.net/konzepte-spieltheorie.html)."
)
