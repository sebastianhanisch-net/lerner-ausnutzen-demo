"""Presets: Vollständigkeit, gültige Stufen, Standard-Preset = Standardeinstellungen; Einrasten der Permalink-Werte."""

import lau_constants as C
import lau_evaluation as ev
import lau_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_valid_steps():
    for preset in C.PRESETS.values():
        for key, state_key in P.PRESET_KEYS.items():
            assert preset[key] in P.SETTING_SPECS[state_key].optionen, (key, preset[key])


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS[next(iter(C.PRESETS))]) == ev.Settings()


def test_presets_are_pairwise_different():
    assert len({tuple(sorted(p.items())) for p in C.PRESETS.values()}) == len(C.PRESETS)


def test_setting_specs_cover_every_preset_key_and_bounds_are_options():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    for spec in P.SETTING_SPECS.values():
        assert spec.default in spec.optionen and spec.lo in spec.optionen and spec.hi in spec.optionen


def test_permalink_values_snap_to_the_next_step():
    s = P.SETTING_SPECS
    assert P.einrasten(s["T_slider"], "12345") == 10000
    assert P.einrasten(s["T_slider"], "999999999") == 100000
    assert P.einrasten(s["T_slider"], "-5") == 100
    assert P.einrasten(s["alpha_slider"], "47") == 45
    assert P.einrasten(s["alpha_slider"], "0") == 5
    assert P.einrasten(s["eps_slider"], "0.11") == 0.1
    assert P.einrasten(s["eps_slider"], "nan") is None
    assert P.einrasten(s["eps_slider"], "abc") is None
    assert P.einrasten(s["lerner_radio"], "swap") == "swap"
    assert P.einrasten(s["lerner_radio"], "exp3") is None
