"""The sin/cos day-of-year round trip must land on the kit's climatology slot (within 1 day) for every date."""
import datetime as dt

from monsoon_r1 import contract as C
from monsoon_r1.stats import _doy_index

from monsoonverse.calendar import clim_slot, doy_from_sincos, slots_for_rollout


def _all_days(y0=2004, y1=2025):
    d = dt.date(y0, 1, 1)
    while d.year <= y1:
        yield d
        d += dt.timedelta(days=1)


def test_roundtrip_every_day_within_one_slot():
    worst = 0
    for d in _all_days():
        s, c = C.doy_sincos(d.timetuple().tm_yday)
        got = clim_slot(doy_from_sincos(s, c))
        want = _doy_index(d)
        diff = min(abs(got - want), 366 - abs(got - want))
        worst = max(worst, diff)
    assert worst <= 1


def test_rollout_slots_advance_one_day():
    s, c = C.doy_sincos(160)
    slots = slots_for_rollout(s, c, 10)
    assert len(slots) == 11
    assert all(b - a == 1 for a, b in zip(slots, slots[1:]))


def test_year_wraps():
    s, c = C.doy_sincos(364)
    slots = slots_for_rollout(s, c, 4)
    assert slots[0] == 364 and slots[1] == 365 and slots[2] == 0
