"""Engine-level contract checks: shapes, validity on odd inputs, zero shock identical, shocks change the output."""
import numpy as np
from monsoon_r1 import contract as C
from monsoon_r1 import scoring as S

from monsoonverse.engine import TwinEngine

ENGINE = TwinEngine()


def _state(seed=0):
    r = np.random.default_rng(seed)
    base = np.array([295.0, 4.0, 2.0, 1.0, 100500.0, 35.0], "f4")[:, None, None]
    st = base + r.normal(0, 1, (3, 6, 32, 36)) * np.array([3, 3, 2, 2, 300, 8], "f4")[None, :, None, None]
    st[:, 1] = np.abs(st[:, 1])
    return st.astype("f4")


def test_shape_and_validity_all_steps():
    for steps in (1, 10, 14, 30):
        out = ENGINE.simulate(_state(), C.doy_sincos(160), steps, None)
        assert out.shape == (steps, 6, 32, 36)
        if steps == 10:
            assert S.validity(out, 10) == []


def test_extreme_inputs_stay_valid():
    st = _state(1)
    st[:, 0] += 80.0           # absurdly hot
    st[:, 1] = 500.0           # absurd rain
    out = ENGINE.simulate(st, C.doy_sincos(10), 10, None)
    assert S.validity(out, 10) == []


def test_zero_shock_identical():
    st = _state(2)
    a = ENGINE.simulate(st, C.doy_sincos(200), 10, None)
    b = ENGINE.simulate(st, C.doy_sincos(200), 10, np.zeros((6, 32, 36), "f4"))
    assert np.array_equal(a, b)


def test_shock_changes_output_near_box():
    st = _state(3)
    std = S.STD_DEFAULT
    base = ENGINE.simulate(st, C.doy_sincos(180), 10, None)
    shock = ENGINE.simulate(st, C.doy_sincos(180), 10, S.make_shock("warm_ocean", st[-1], std))
    r = S.causality_checks(base, shock, C.BOX_BAY_OF_BENGAL, std)
    assert r["nonzero"] and r["localized"] and r["stable"]


def test_input_not_mutated():
    st = _state(4)
    keep = st.copy()
    ENGINE.simulate(st, C.doy_sincos(90), 10, S.make_shock("monsoon_stall", st[-1], S.STD_DEFAULT))
    assert np.array_equal(st, keep)
