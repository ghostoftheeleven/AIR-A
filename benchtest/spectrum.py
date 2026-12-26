"""Narrow-band diagnostics of existing stationary fan-noise recordings.

Use flat, linear PCM. No playback and no connection to a microphone or
other hardware. Candidate screening borrows band geometry from ECMA-418-1
(2nd ed., 2022), clause 10 and Annex B. This is not a conformity test.
"""

import json
import wave
from argparse import ArgumentParser
from dataclasses import dataclass
from math import hypot, isfinite, log10, sqrt
from pathlib import Path

import numpy as np

from .trials import write


def critical_edges(f):
    """Hz. Return both adjacent bands as well as the central band."""
    if not 89.1 <= f < 11200.0:
        raise ValueError("Outside the evaluated PR interval")
    width = 25 + 75 * (1 + 1.4 * (f / 1000) ** 2) ** 0.69
    first = f - width / 2 if f <= 500 else hypot(f, width / 2) - width / 2
    if f <= 1600.0:
        start = 20.0 if f < 171.4 else -149.5 + f * (1.001 - f * 6.9e-5)
        end = 149.5 + f * (1.035 + f * 7.7e-5)
    else:
        start = 6.8 + f * (0.806 - f * 8.2e-6)
        end = 3.3 + f * (1.215 + f * 2.16e-5)
    return start, first, first + width, end


def pr_target(f):
    return 9.0 + 10 * max(0.0, log10(1000.0 / f))


def lth(f):
    """Approximate low threshold, dB re 20 µPa. ECMA-418-1 §9.1."""
    if not 20 <= f < 14000:
        raise ValueError("Outside implemented frequency range")
    if f < 305:
        v = (f - 167.5) / 87.3212
        a = (1.415532, -2.451068, 1.498869, -6.983224, 8.621226)
    elif f < 2230:
        v = (f - 1157.5) / 488.582
        a = (0.397994, -0.891839, -0.815138, -1.221319, -7.600754)
    else:
        v = (f - 7250) / 3033.25
        a = (1.584978, -2.766599, -6.906192, 10.138553, -3.149339)
    return float(np.polyval(a, v))


def pcm(data, width, channels, chosen):
    """Decode 16/24/32 bit little-endian integer PCM without collapsing channels."""
    if not 1 <= chosen <= channels:
        raise ValueError("Missing selected audio channel")
    if width in (2, 4):
        ints = np.frombuffer(data, dtype="<i" + str(width))
    elif width == 3:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] + (b[:, 1] << 8) + (b[:, 2] << 16)
        ints = (ints ^ 0x800000) - 0x800000
    else:
        raise ValueError("PCM WAV 16, 24 or 32 bit required")
    ints = ints.reshape(-1, channels)[:, chosen - 1]
    full = 2 ** (8 * width - 1)
    if np.any((ints == -full) | (ints == full - 1)):
        raise ValueError("Possible clipping at full scale")
    return ints.astype(float) / full


def window_power(signal, weights):
    """Per-bin one-sided mean squares. DC removed. Sum obeys Parseval."""
    if len(signal) != len(weights):
        raise ValueError("Window mismatch")
    centered = (signal - signal.mean()) * weights
    spec = abs(np.fft.rfft(centered)) ** 2 / (len(signal) * (weights @ weights))
    spec[1 : 1 + (len(signal) - 1) // 2] *= 2.0
    return spec


@dataclass(frozen=True)
class Spectrum:
    rate: int
    length: int
    count: int
    mean: np.ndarray
    std: np.ndarray
    duration: float
    peak: float

    @property
    def df(self):
        return self.rate / self.length


def read_pcm(file, channel=1, t=1.0, minimum=10.0):
    with wave.open(str(file), "rb") as f:
        rate = f.getframerate()
        if f.getcomptype() != "NONE" or rate < 32000 or rate > 192000:
            raise ValueError(f"{file}: use uncompressed 32–192 kHz PCM")
        width = f.getsampwidth()
        channels = f.getnchannels()
        if not 0.5 <= t <= 4.0 or channels > 16:
            raise ValueError("Unsupported FFT length or channel count")
        n = 2 * round(rate * t / 2)
        step = n // 2
        duration = f.getnframes() / rate
        if duration < minimum or duration < t:
            raise ValueError(f"{file}: too short")
        w = np.hanning(n + 1)[:-1]
        s1 = np.zeros(n // 2 + 1)
        s2 = s1.copy()
        p = pcm(f.readframes(n), width, channels, channel)
        count = 0
        peak = 0.0
        samples = len(p)
        while len(p) == n:
            x = window_power(p, w)
            s1 += x
            s2 += x * x
            peak = max(peak, float(abs(p).max()))
            count += 1
            added = pcm(f.readframes(step), width, channels, channel)
            samples += len(added)
            p = np.r_[p[step:], added]
        if samples != f.getnframes():
            raise ValueError(f"{file}: truncated WAV")
    if count == 0 or s1.sum() <= 0:
        raise ValueError(f"{file}: no usable sound pressure data")
    return Spectrum(
        rate,
        n,
        count,
        s1 / count,
        np.sqrt(np.maximum(0.0, s2 / count - (s1 / count) ** 2)),
        duration,
        peak,
    )


def band(a, df, lower, upper):
    """Split edge bins linearly. Units of a are mean-square per FFT bin."""
    if not 0 <= lower < upper <= df * (len(a) - 1) + 1.0e-9:
        raise ValueError("Incomplete spectrum")
    left = max(0, int(np.floor(lower / df - 0.5)))
    right = min(len(a), int(np.ceil(upper / df + 0.5)) + 1)
    idx = np.arange(left, right) * df
    factor = (
        np.maximum(
            0.0, np.minimum(upper, idx + 0.5 * df) - np.maximum(lower, idx - 0.5 * df)
        )
        / df
    )
    return float(a[left:right] @ factor)


def ratio(num, den):
    return 10 * log10(num / den) if num > 0 and den > 0 else None


def prominence(a, df, f):
    if not 89.1 <= f < 11200.0:
        return None
    low, start, stop, high = critical_edges(f)
    if high > df * (len(a) - 1):
        return None
    pl = band(a, df, low, start)
    pu = band(a, df, stop, high)
    pm = band(a, df, start, stop)
    if f <= 171.4:
        pl *= 100 / (start - low)
    return ratio(pm, 0.5 * (pl + pu))


def calibration(spectrum, db, frequency=1000.0):
    """Pa per floating-point unit RMS, for a known acoustic calibration recording."""
    if not 20 < frequency < 15000 or not 30 <= db <= 140:
        raise ValueError("Check calibration reference")
    df = spectrum.df
    idx = int(np.argmax(spectrum.mean))
    if abs(idx * df - frequency) > max(3.0, frequency * 0.01):
        raise ValueError("Wrong calibration frequency")
    rms2 = band(spectrum.mean, df, idx * df - 4 * df, idx * df + 4 * df)
    if rms2 < 0.95 * spectrum.mean.sum():
        raise ValueError("Impure calibration recording")
    return 2.0e-5 * 10 ** (db / 20) / sqrt(rms2)


def candidates(active, off_a, off_b, rpm, blades, scale=None):
    """Screen peaks, assigning tentative orders using actual shaft speed.

    The raw unweighted ON spectrum is used for PR. A second independent
    diagnostic asks whether a narrow peak also stands out above both OFFs.
    """
    if any((active.length, active.rate) != (e.length, e.rate) for e in (off_a, off_b)):
        raise ValueError("Recordings need the same sample rate and analysis window")
    if (
        not isfinite(rpm)
        or rpm <= 0
        or blades < 1
        or (scale is not None and (not isfinite(scale) or scale <= 0))
    ):
        raise ValueError("Check tachometer, blade count and calibration")
    a = active.mean
    df = active.df
    centers = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:])) + 1
    centers = centers[(centers * df >= 20) & (centers * df < 11200)]
    lines = []
    order0 = rpm / 60
    bpf = blades * order0
    for i in centers:
        f = float(i * df)
        radius = max(4, round(16 / df))
        # Robust floor from a ±16 Hz neighbourhood excluding the peak.
        floor = np.r_[a[max(i - radius, 1) : i - 2], a[i + 3 : i + radius + 1]]
        base = float(np.median(floor))
        if a[i] <= 0 or a[i] < base * 10 ** (0.8):
            continue
        region = slice(i - 2, i + 3)
        peak = float(a[region].sum())
        off = max(float(s.mean[region].sum()) for s in (off_a, off_b))
        contrast = ratio(peak, off)
        pr = prominence(a, df, f)
        target = pr_target(f) if pr is not None else None
        db = ratio(peak * scale**2, 4.0e-10) if scale is not None else None
        close = max(1, round(f / bpf))
        distance = abs(f - close * bpf)
        # 2% order tolerance is a user-facing screening choice. It is not a
        # measurement of coherence with the tachometer or proof of a source.
        hint = close if distance <= max(2.0 * df, 0.02 * close * bpf) else None
        lines.append(
            {
                "peak_Hz": f,
                "order": f / order0,
                "near_blade_harmonic": hint,
                "bpf_delta_Hz": f - close * bpf if hint is not None else None,
                "bins_rms_dBFS": ratio(peak, 1.0),
                "bins_dB_SPL": db,
                "local_peak_dB": ratio(float(a[i]), base),
                "on_minus_louder_off_dB": contrast,
                "candidate_added_line": bool(contrast is not None and contrast >= 6.0),
                "raw_PR_dB": pr,
                "PR_criterion_dB": target,
                "raw_PR_above": pr >= target if target is not None else None,
                "low_level_reference_dB": lth(f) + 10,
                "bins_above_reference": db > lth(f) + 10 if db is not None else None,
            }
        )
    return sorted(
        lines, key=lambda x: (not x["candidate_added_line"], -x["bins_rms_dBFS"])
    )


def run(
    before,
    on,
    after,
    rpm,
    blades,
    out,
    channel=1,
    seconds=1.0,
    pa_per_unit=None,
    cal=None,
    cal_db=None,
    cal_hz=1000.0,
):
    if (cal is None) != (cal_db is None) or (
        cal is not None and pa_per_unit is not None
    ):
        raise ValueError(
            "Supply both calibrator file and level, or a known Pa/unit gain"
        )
    spectra = [read_pcm(path, channel, seconds) for path in (before, on, after)]
    first, active, last = spectra
    if cal is not None:
        ref = read_pcm(cal, channel, seconds, minimum=max(3.0, seconds))
        if ref.rate != active.rate:
            raise ValueError("Different calibration sample rate")
        pa_per_unit = calibration(ref, cal_db, cal_hz)
    tones = candidates(active, first, last, rpm, blades, pa_per_unit)
    meta = {
        "rate_Hz": active.rate,
        "used_channel": channel,
        "bin_Hz": active.df,
        "duration_s": [x.duration for x in spectra],
        "windows": [x.count for x in spectra],
        "peak_sample": [x.peak for x in spectra],
        "flat_recording_assumed": True,
        "rpm": rpm,
        "blades": blades,
        "blade_pass_Hz": blades * rpm / 60,
        "pa_per_unit": pa_per_unit,
        "candidates": len(tones),
        "added": sum(x["candidate_added_line"] for x in tones),
        "note": "Review only. No standard compliance or audibility inference. Spectra contain no phase or audio.",
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    if tones:
        write(out / "peaks.csv", tones)
    np.savez_compressed(
        out / "spectra.npz",
        frequency_Hz=np.arange(len(active.mean)) * active.df,
        before=first.mean,
        on=active.mean,
        after=last.mean,
        on_sd=active.std,
    )
    (out / "analysis.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    return meta


if __name__ == "__main__":
    cli = ArgumentParser(
        description="Поиск тонов в уже записанном шуме. Линейные PCM WAV, без фильтра A"
    )
    for x in ("before", "on", "after", "out"):
        cli.add_argument(x, type=Path)
    cli.add_argument("--rpm", required=True, type=float)
    cli.add_argument("--blades", required=True, type=int)
    cli.add_argument("--channel", type=int, default=1)
    cli.add_argument("--seconds", type=float, default=1.0)
    cli.add_argument("--pa-per-unit", type=float)
    cli.add_argument("--cal", type=Path)
    cli.add_argument("--cal-db", type=float)
    cli.add_argument("--cal-hz", type=float, default=1000.0)
    try:
        print(json.dumps(run(**vars(cli.parse_args())), ensure_ascii=False, indent=2))
    except (ValueError, TypeError, wave.Error, OSError, EOFError) as err:
        cli.error(str(err))
