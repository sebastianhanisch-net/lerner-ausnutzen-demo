"""Permalink (Begrenzen und Einrasten) und Presets (Standardmuster aus dem Demo-Portfolio). Die Demo würfelt nicht, es gibt
deshalb keinen Zufalls-Seed."""

from dataclasses import dataclass

import streamlit as st

import lau_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object = None
    hi: object = None
    optionen: tuple | None = None     # nur diese Werte sind gültig (Auswahlregler)


SETTING_SPECS = {
    "lerner_radio": SettingSpec("lerner", str, C.DEFAULT_LERNER, "hedge", "swap", tuple(C.LERNER_NAMEN)),
    "T_slider": SettingSpec("T", int, C.DEFAULT_T, C.T_STUFEN[0], C.T_STUFEN[-1], C.T_STUFEN),
    "alpha_slider": SettingSpec("alpha", int, C.DEFAULT_ALPHA, C.ALPHA_MIN, C.ALPHA_MAX, tuple(range(C.ALPHA_MIN, C.ALPHA_MAX + 1, C.ALPHA_SCHRITT))),
    "eps_slider": SettingSpec("eps", float, C.DEFAULT_EPS, C.EPS_STUFEN[0], C.EPS_STUFEN[-1], C.EPS_STUFEN),
}
PRESET_KEYS = {"lerner": "lerner_radio", "T": "T_slider", "alpha": "alpha_slider", "eps": "eps_slider"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def einrasten(spec: SettingSpec, roh: str):
    """Wert aus der Adresszeile auf eine gültige Stufe bringen; None, wenn er unlesbar ist."""
    if spec.caster is str:
        return roh if roh in spec.optionen else None
    try:
        wert = float(roh)
    except (ValueError, TypeError):
        return None
    if wert != wert:  # NaN
        return None
    return min(spec.optionen, key=lambda o: (abs(o - wert), o))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf gültige Stufen gebracht."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = einrasten(spec, qp[spec.url_param])
            if wert is not None:
                st.session_state[state_key] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )
