"""Gemeinsame Fixtures: die Mini-Instanz, an der der Kern von Hand geprüft wird.

T = 4, erste Hälfte Oben, dann Unten, ε = 0,1. Aufsummierte Gewinne des Lerners (Links, Mitte, Rechts) nach den Runden 1 bis 4:
(0,1; −1; 0), (0,2; −2; 0), (−0,8; −1; 0), (−1,8; 0; 0)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lau_algorithm as A  # noqa: E402


@pytest.fixture
def mini():
    u_opt, u_lrn = A.spiel(0.1)
    return u_opt, u_lrn, A.zwei_phasen(0.5, 4)
