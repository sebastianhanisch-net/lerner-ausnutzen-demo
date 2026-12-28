"""Regler-Stufen, Farben und Presets."""

LERNER_NAMEN = {"hedge": "Hedge (kein externes Regret)", "swap": "Blum/Mansour (kein Swap-Regret)"}
LERNER_KURZ = {"hedge": "Hedge", "swap": "Blum/Mansour"}
DEFAULT_LERNER = "hedge"

T_STUFEN = (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000)
DEFAULT_T = 10000
ALPHA_MIN, ALPHA_MAX, ALPHA_SCHRITT, DEFAULT_ALPHA = 5, 95, 5, 50      # Anteil Oben in Prozent
EPS_STUFEN = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
DEFAULT_EPS = 0.1

SPALTEN_FARBEN = {"Links": "#4c78a8", "Mitte": "#e45756", "Rechts": "#2F6B65"}
FARBE_GEWINN = "#b8860b"
FARBE_HEDGE = "#2F6B65"
FARBE_SWAP = "#8e5ea2"
FARBE_GRENZE = "rgba(128,128,128,0.9)"

GEWINN_SCHWELLE = 0.01       # ab hier heißt es "mehr als V"
BILD_PUNKTE = 500            # Stützpunkte je Kurve im Hauptbild

PRESETS = {
    "Standardfall: Hedge, 10.000 Runden": {"lerner": "hedge", "T": 10000, "alpha": 50, "eps": 0.1},
    "Lerner ohne Swap-Regret": {"lerner": "swap", "T": 10000, "alpha": 50, "eps": 0.1},
    "Kurzes Spiel: 100 Runden": {"lerner": "hedge", "T": 100, "alpha": 50, "eps": 0.1},
    "Zu früh umgeschaltet": {"lerner": "hedge", "T": 10000, "alpha": 20, "eps": 0.1},
}
PRESET_HELP = {
    "Standardfall: Hedge, 10.000 Runden": "Der Optimierer spielt die erste Hälfte Oben, dann Unten. Der Lerner gewichtet seine Spalten nach dem bisherigen Gewinn.",
    "Lerner ohne Swap-Regret": "Derselbe Plan gegen einen Lerner, der auf lange Sicht auch nachträgliches Ersetzen einzelner Spalten nicht bereut.",
    "Kurzes Spiel: 100 Runden": "Derselbe Plan, aber das Spiel ist nach 100 Runden vorbei.",
    "Zu früh umgeschaltet": "Nur 20 Prozent der Runden Oben: Der Lerner wechselt gegen Ende zu Mitte, und das kostet den Optimierer.",
}
