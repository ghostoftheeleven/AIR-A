"""Numerical fixtures. No experimental data and no capture devices.
Use an independent high-accuracy fixed-step RK4 model for regression.
"""

from fractions import Fraction
from math import cos, sin

import numpy as np

from . import tracking
from .pendulum import Rig

RIG = Rig(40.0, 755.0, cords_g=0.12, ratio=1.056)
EXCESS = 7.123
B = 0.05
K = 0.6
THETA = 0.052


def sample(ts, rig=RIG, excess=EXCESS, b=B, k=K, q0=THETA, speed=0.0, origin=0.0):
    """Integrate via generalized momentum rather than the solver's rate ODE."""
    L = rig.length
    inertia = excess + rig.mass_g + rig.cords_g / 3.0 + rig.tare_excess_g
    force = (rig.mass_g + 0.5 * rig.cords_g) * rig.gravity / L
    dm = rig.ratio - 1.0

    def rhs(state):
        q, p = state
        w = p / (inertia * (1.0 + dm * sin(q) ** 2))
        torque = (
            inertia * dm * w * w * sin(q) * cos(q)
            - force * sin(q)
            - inertia * (b * w + k * L * w * abs(w))
        )
        return np.array([w, torque])

    states = [np.array([q0, speed * inertia * (1.0 + dm * sin(q0) ** 2)])]
    for h in np.diff(ts):
        y = states[-1].copy()
        n = max(1, int(np.ceil(h / 0.003)))
        for _ in range(n):
            dt = h / n
            k1 = rhs(y)
            k2 = rhs(y + 0.5 * dt * k1)
            k3 = rhs(y + 0.5 * dt * k2)
            k4 = rhs(y + dt * k3)
            y += (k1 + 2 * k2 + 2 * k3 + k4) * (dt / 6.0)
        states.append(y)
    q = np.array(states)[:, 0]
    return np.sin(q) * rig.length_mm + origin, (1.0 - np.cos(q)) * rig.length_mm


def movie(file, seconds=13.0, fps=48, drop=True):
    """Nonuniform presentation timestamps and three plain calibration markers."""
    import av
    import cv2

    cv2.setNumThreads(1)
    rng = np.random.default_rng(133)
    pts = np.round((np.arange(int(fps * seconds)) / fps) * 1000.0).astype(int)
    pts[1:] += rng.integers(-2, 3, len(pts) - 1)
    times = pts * 0.001
    x, z = sample(times)
    tiles = {
        k: np.kron(tracking.fiducial_array(k), np.ones((12, 12), dtype=np.uint8))
        for k in (tracking.MOBILE, *tracking.FIXED)
    }
    base = Fraction(1, 1000)
    with av.open(str(file), mode="w", format="matroska") as writer:
        stream = writer.add_stream("ffv1", rate=fps)
        stream.codec_context.width, stream.codec_context.height = 640, 288
        stream.codec_context.pix_fmt = "gray"
        stream.time_base = stream.codec_context.time_base = base
        stream.codec_context.thread_count = 1
        for n, (stamp, t, dx, dz) in enumerate(zip(pts, times, x, z)):
            img = np.full((288, 640), 241, np.uint8)
            offset = np.array([0.78 * sin(2.42 * t), 0.94 * cos(1.11 * t)])
            for label, (X, Y) in zip(
                tiles, [(320.0 + 2 * dx, 135.0 - 2 * dz), (62.0, 138.0), (578.0, 138.0)]
            ):
                if drop and n % 89 == 23 and label == 7:
                    continue
                origin = np.array([X, Y]) + offset - 36.0
                col, row = np.floor(origin).astype(int) - 5
                mat = np.eye(2, 3)
                mat[:, 2] = origin - [col, row]
                img[row : row + 82, col : col + 82] = cv2.warpAffine(
                    tiles[label], mat, (82, 82), borderValue=241
                )
            cv2.putText(
                img,
                "SYNTHETIC  |  P1 TRACKER",
                (12, 270),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                62,
                1,
            )
            img = cv2.GaussianBlur(img, (3, 3), 0.69)
            frame = av.VideoFrame.from_ndarray(img, format="gray")
            frame.pts = int(stamp)
            frame.time_base = base
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    return times, x, z
