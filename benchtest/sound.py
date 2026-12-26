"""Energy arithmetic for steady A-weighted LAeq windows at one receiver."""

from math import fsum, isfinite, log10


def level_db(energy):
    if not isfinite(energy) or energy <= 0:
        raise ValueError("Nonpositive sound energy")
    return 10 * log10(energy)


def energy(level):
    if not isfinite(level) or not -100 <= level <= 200:
        raise ValueError("A level in dB is outside the input range")
    return 10 ** (level / 10)


def average_db(values):
    return level_db(fsum(energy(t) for t in values) / len(values))


def difference(on, off):
    """Energy subtraction, only for qualified pairs with adequate contrast."""
    if on - off < 6 - 1.0e-10:
        return None
    return level_db(energy(on) - energy(off))


def budget(room=25.0, limit=1.0, channels=4, other=None):
    """Independent sources at the same actual listening point."""
    if not 0 < limit <= 20 or not isinstance(channels, int) or channels < 1:
        raise ValueError("Invalid allowed change or channel count")
    available = energy(room) * (energy(limit) - 1.0)
    rest = available - (energy(other) if other is not None else 0.0)
    if rest <= 0:
        raise ValueError("Other noise already consumes the budget")
    one = level_db(rest / channels)
    return {
        "room_dBA": room,
        "rise_dB": limit,
        "whole_dBA": level_db(available),
        "channels": channels,
        "other_dBA": other,
        "one_dBA": one,
        "measured_off_max_6dB": one - level_db(energy(6) - 1),
        "measured_off_max_10dB": one - level_db(energy(10) - 1),
        "expected_rise_one_dB": level_db(1 + energy(one) / energy(room)),
    }


def bracket(before, after, with_source, error, self_noise_max):
    """Conservative sensitivity to two observed backgrounds and level error.

    error in dB is a per-window absolute allowance, not a standard deviation.
    Both OFF windows include the measurement chain. For a common, stationary
    self-noise energy it cancels in ON minus OFF, but can dilute their ratio.
    """
    if not isfinite(error) or error <= 0:
        raise ValueError("Specify a positive error allowance")
    off = average_db([before, after])
    on = average_db(with_source)
    lo_off = min(before, after) - error
    hi_off = max(before, after) + error
    lo_on = min(with_source) - error
    hi_on = max(with_source) + error
    raw = on - off
    lo = lo_on - hi_off
    hi = hi_on - lo_off
    floor = energy(self_noise_max)
    base = energy(lo_off) - floor
    rise_upper = None
    if base > 0:
        # The worst *positive* change is at maximum possible common floor.
        increase = max(0.0, energy(hi_on) - energy(lo_off))
        rise_upper = level_db(1 + increase / base)
    # Bounds are withheld whenever separation is not demonstrated for every
    # pair of window/error extremes. Never report a negative/zero source.
    source_lo = difference(lo_on, hi_off)
    source = source_hi = None
    if source_lo is not None:
        source = difference(on, off)
        source_hi = difference(hi_on, lo_off)
    return {
        "off_dBA": off,
        "on_dBA": on,
        "delta_dB": raw,
        "drift_off_dB": abs(before - after),
        "drift_on_dB": max(with_source) - min(with_source),
        "floor_margin_dB": lo_off - self_noise_max,
        "delta_low_dB": lo,
        "delta_high_dB": hi,
        "room_rise_upper_dB": rise_upper,
        "source_dBA": source,
        "source_low_dBA": source_lo,
        "source_high_dBA": source_hi,
    }
