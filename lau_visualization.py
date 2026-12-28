"""Plotly-Abbildungen (alle Achsen gesperrt, damit Touch-Scrollen nicht am Bild hängt)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import lau_algorithm as A
import lau_constants as C


def stuetzstellen(T: int, k: int, punkte: int = C.BILD_PUNKTE) -> np.ndarray:
    """Rundenindizes für das Bild: gleichmäßig verteilt, dazu die letzte Runde vor und die erste nach dem Umschalten."""
    idx = np.linspace(0, T - 1, min(T, punkte)).round().astype(int)
    extra = [i for i in (k - 1, k) if 0 <= i < T]
    return np.unique(np.concatenate([idx, extra]).astype(int))


def laufender_mittelwert(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x) / np.arange(1, len(x) + 1)


def _sperren(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(dragmode=False)
    return fig


def build_haupt(lauf: A.Lauf, k: int) -> go.Figure:
    """Oben die Spaltenwahl des Lerners (gestapelt), darunter der bisherige Gewinn je Runde des Optimierers gegen V = 0."""
    idx = stuetzstellen(lauf.T, k)
    x = idx + 1
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.55, 0.45],
                        subplot_titles=("Welche Spalte der Lerner wählt (Wahrscheinlichkeit)", "Gewinn des Optimierers je Runde, Mittel bis hierhin"))
    for j, name in enumerate(A.SPALTEN):
        fig.add_trace(go.Scatter(x=x, y=lauf.y[idx, j], name=name, mode="lines", stackgroup="y", line={"width": 0},
                                 fillcolor=C.SPALTEN_FARBEN[name], hovertemplate="Runde %{x}: %{y:.2f}<extra>" + name + "</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=laufender_mittelwert(lauf.opt)[idx], name="Optimierer je Runde", mode="lines",
                             line={"color": C.FARBE_GEWINN, "width": 3}, hovertemplate="Runde %{x}: %{y:.2f}<extra></extra>"), row=2, col=1)
    fig.add_hline(y=0, line={"color": C.FARBE_GRENZE, "dash": "dash"}, annotation_text="V = 0 (beste feste Ansage)", annotation_position="bottom left", row=2, col=1)
    if 0 < k < lauf.T:
        fig.add_vline(x=k + 0.5, line={"color": C.FARBE_GRENZE, "width": 1.5, "dash": "dot"}, row="all", col=1)
        fig.add_annotation(x=k + 0.5, y=1.0, xref="x", yref="y", text="ab hier Unten", showarrow=False, xanchor="left", yanchor="bottom",
                           bgcolor="rgba(255,255,255,0.88)", font={"color": "#222"})
    fig.update_yaxes(range=[0, 1.12], row=1, col=1)
    fig.update_xaxes(title_text="Runde", row=2, col=1)
    fig.update_layout(height=520, margin={"l": 10, "r": 10, "t": 40, "b": 10}, legend={"orientation": "h", "y": -0.16, "x": 0})
    return _sperren(fig)


def build_exp1(zeilen: list[dict]) -> go.Figure:
    fig = go.Figure()
    stile = {("hedge", 0.1): (C.FARBE_HEDGE, "solid", "Hedge, ε = 0,1"), ("hedge", 0.01): (C.FARBE_HEDGE, "dash", "Hedge, ε = 0,01"),
             ("swap", 0.1): (C.FARBE_SWAP, "solid", "Blum/Mansour, ε = 0,1"), ("swap", 0.01): (C.FARBE_SWAP, "dash", "Blum/Mansour, ε = 0,01")}
    for (lerner, eps), (farbe, strich, name) in stile.items():
        sel = [z for z in zeilen if z["lerner"] == lerner and z["eps"] == eps]
        fig.add_trace(go.Scatter(x=[z["T"] for z in sel], y=[z["opt"] for z in sel], name=name, mode="lines+markers",
                                 line={"color": farbe, "dash": strich}, hovertemplate="T = %{x}: %{y:.2f}<extra>" + name + "</extra>"))
    fig.add_hline(y=0, line={"color": C.FARBE_GRENZE, "dash": "dot"}, annotation_text="V = 0")
    fig.add_hline(y=0.9, line={"color": C.FARBE_GRENZE, "dash": "dot"}, annotation_text="Grenzwert 0,9 (ε = 0,1)")
    fig.update_xaxes(type="log", title_text="Länge des Spiels T (logarithmisch)")
    fig.update_yaxes(title_text="Gewinn des Optimierers je Runde")
    fig.update_layout(height=380, margin={"l": 10, "r": 10, "t": 20, "b": 10}, legend={"orientation": "h", "y": -0.25})
    return _sperren(fig)


def build_exp2(zeilen: list[dict], eps: float) -> go.Figure:
    fig = go.Figure()
    for lerner, farbe, name in (("hedge", C.FARBE_HEDGE, "Hedge"), ("swap", C.FARBE_SWAP, "Blum/Mansour")):
        sel = [z for z in zeilen if z["lerner"] == lerner]
        fig.add_trace(go.Scatter(x=[z["alpha"] for z in sel], y=[z["opt"] for z in sel], name=name, mode="lines+markers",
                                 line={"color": farbe}, hovertemplate="%{x} % Oben: %{y:.2f}<extra>" + name + "</extra>"))
    alphas = list(range(C.ALPHA_MIN, C.ALPHA_MAX + 1))
    fig.add_trace(go.Scatter(x=alphas, y=[A.grenzwert_fuehrender(a / 100, eps) for a in alphas], name="Grenzwert für sehr lange Spiele",
                             mode="lines", line={"color": C.FARBE_GRENZE, "dash": "dash"}))
    fig.add_hline(y=0, line={"color": C.FARBE_GRENZE, "dash": "dot"}, annotation_text="V = 0")
    fig.update_xaxes(title_text="Anteil der Runden mit Oben (Prozent)")
    fig.update_yaxes(title_text="Gewinn des Optimierers je Runde")
    fig.update_layout(height=380, margin={"l": 10, "r": 10, "t": 20, "b": 10}, legend={"orientation": "h", "y": -0.25})
    return _sperren(fig)
