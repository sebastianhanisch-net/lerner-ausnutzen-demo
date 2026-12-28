"""AppTest: jedes Preset, jeder Regler an beiden Rändern, Permalink, PDF."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import lau_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(**query) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for k, v in query.items():
        at.query_params[k] = str(v)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _ok(at):
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _metrik(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_app_loads_with_the_default_setting():
    at = _app()
    assert _metrik(at, "Optimierer je Runde") == "0,74"
    assert _metrik(at, "Externes Regret je Runde") == "0,004"
    assert _metrik(at, "Swap-Regret je Runde") == "0,386"
    assert [w.value for w in at.warning]           # Kernfrage: mehr als V


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset_runs_and_shows_the_expected_verdict(name):
    at = _app()
    _ok(at.sidebar.button(key=f"preset_{name}").click().run())
    art = {"Standardfall: Hedge, 10.000 Runden": "warning", "Lerner ohne Swap-Regret": "success",
           "Kurzes Spiel: 100 Runden": "warning", "Zu früh umgeschaltet": "info"}[name]
    texte = {"warning": at.warning, "success": at.success, "info": at.info}[art]
    assert any("je Runde" in t.value and "V = 0" in t.value for t in texte), (name, art)


@pytest.mark.parametrize("edge", ["min", "max"])
def test_alpha_slider_at_both_ends(edge):
    at = _app()
    sl = at.sidebar.slider(key="alpha_slider")
    _ok(sl.set_value(int(sl.min if edge == "min" else sl.max)).run())


@pytest.mark.parametrize("T", [C.T_STUFEN[0], C.T_STUFEN[-1]])
@pytest.mark.parametrize("lerner", ["hedge", "swap"])
def test_runden_at_both_ends_for_both_learners(T, lerner):
    at = _app()
    at.sidebar.radio(key="lerner_radio").set_value(lerner)
    _ok(at.sidebar.select_slider(key="T_slider").set_value(T).run())


@pytest.mark.parametrize("eps", [C.EPS_STUFEN[0], C.EPS_STUFEN[-1]])
def test_eps_at_both_ends(eps):
    at = _app()
    _ok(at.sidebar.select_slider(key="eps_slider").set_value(eps).run())


def test_extreme_corner_all_ends_at_once():
    at = _app()
    at.sidebar.radio(key="lerner_radio").set_value("swap")
    at.sidebar.select_slider(key="T_slider").set_value(C.T_STUFEN[0])
    at.sidebar.slider(key="alpha_slider").set_value(C.ALPHA_MIN)
    _ok(at.sidebar.select_slider(key="eps_slider").set_value(C.EPS_STUFEN[0]).run())


def test_permalink_is_read_and_snapped():
    at = _app(lerner="swap", T=2100, alpha=42, eps=0.21)
    assert at.sidebar.radio(key="lerner_radio").value == "swap"
    assert at.sidebar.select_slider(key="T_slider").value == 2000
    assert at.sidebar.slider(key="alpha_slider").value == 40
    assert at.sidebar.select_slider(key="eps_slider").value == 0.2


def test_broken_permalink_falls_back_to_defaults():
    at = _app(lerner="x", T="abc", alpha="", eps="inf")
    assert at.sidebar.radio(key="lerner_radio").value == "hedge"
    assert at.sidebar.select_slider(key="T_slider").value == C.DEFAULT_T
    assert at.sidebar.slider(key="alpha_slider").value == C.DEFAULT_ALPHA


def test_pdf_button_offers_a_download():
    at = _app()
    at.button(key="pdf_knopf").click().run()
    assert not at.exception and at.session_state["pdf"][0][:4] == b"%PDF"
