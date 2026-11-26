"""Day-of-year handling from the [sin, cos] pair sent with each request.

The contract encodes the last input day as [sin(2*pi*doy/365), cos(2*pi*doy/365)]. No calendar dates are used anywhere.
Climatology tables have 366 slots: slot 0 = 1 January, slot 59 = 29 February, slot 60 = 1 March, slot 365 = 31 December.
"""
import math

YEAR_DAYS = 365.0


def doy_from_sincos(sin_v: float, cos_v: float) -> float:
    """Recover the day of year (1..365, fractional) from its sin/cos encoding."""
    ang = math.atan2(float(sin_v), float(cos_v)) % (2.0 * math.pi)
    doy = ang * YEAR_DAYS / (2.0 * math.pi)
    return YEAR_DAYS if doy < 0.5 else doy


def clim_slot(doy: float) -> int:
    """Map a day of year (1..365, non-leap numbering) to a 366-slot climatology index."""
    d = int(round(doy)) % 365
    d = 365 if d == 0 else d
    return d - 1 if d <= 59 else d


def slots_for_rollout(sin_v: float, cos_v: float, steps: int) -> list:
    """Climatology slots for the last input day (index 0) and each forecast day 1..steps."""
    d0 = doy_from_sincos(sin_v, cos_v)
    return [clim_slot(d0 + k) for k in range(steps + 1)]


def slot_sincos(slot: int) -> tuple:
    """Seasonal phase of a climatology slot (used as a model input; identical in training and serving)."""
    doy = slot + 1 if slot <= 58 else (59.5 if slot == 59 else float(slot))
    return sincos(doy)


def sincos(doy: float) -> tuple:
    """Encode a day of year the same way the contract does."""
    a = 2.0 * math.pi * doy / YEAR_DAYS
    return math.sin(a), math.cos(a)
