"""Developable inner volume surrogate. No gas pressure, no load-bearing role."""

from itertools import pairwise
from math import cos, pi, sin

import numpy as np

from motion.sheets import RADIUS

from . import folds as f

N = 12
ANGLE = 2 * pi / N
T = np.arange(1, 8) * pi / 8
C, S = np.cos(T), np.sin(T)
FACTOR = (
    N
    * sin(ANGLE)
    / 6
    * np.sum(-np.diff(C) * (S[:-1] ** 2 + S[1:] ** 2 + S[1:] * S[:-1]))
)
VOLUME = 4 * pi / 3 * (1000 * RADIUS / f.RATIO) ** 3
R = (VOLUME / FACTOR) ** (1 / 3)
LATS = R * C
RADII = R * S
WIDTHS = 2 * RADII * sin(ANGLE / 2)
RUN = np.cumsum(np.r_[0, np.hypot(np.diff(LATS), np.diff(RADII) * cos(ANGLE / 2))])
ENDS = np.stack([RUN, WIDTHS / 2], axis=1)
NECK = f.PT["o"][1] - LATS[0]
HEX = 17.0
STOCK = 0.16  # mm per wall, adjust after the dry fit
TUBE = NECK - 2 * STOCK


def faces():
    """Watertight ring mesh, positive signed volume."""
    vec = np.arange(N) * ANGLE
    nodes = np.stack(
        [
            RADII[:, None] * np.cos(vec),
            LATS[:, None] * np.ones_like(vec),
            RADII[:, None] * np.sin(vec),
        ],
        axis=2,
    )
    for j in range(N):
        k = (j + 1) % N
        for a, b in pairwise(nodes):
            yield np.array([a[j], a[k], b[j]])
            yield np.array([a[k], b[k], b[j]])
        for i, x, y in ((0, k, j), (-1, j, k)):
            yield np.array([[0, LATS[i], 0], nodes[i, x], nodes[i, y]])


def shape():
    return np.array(list(faces()))


def check():
    t = shape()
    volume = np.linalg.det(t).sum() / 6
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(normals, axis=1).sum() / 2
    angles = np.sum(normals * t.mean(axis=1), axis=1)
    if np.min(angles) < 1e-8 or abs(volume - VOLUME) > 1e-6:
        raise ValueError(f"Bad cell orientation or size {volume} vs {VOLUME}")
    clearance = (
        min(
            f.s.point_triangle_distance((0, 0, 0), *(np.array(row) * f.R))
            for name, *row in f.s.triangles()
        )
        - R
    )
    if clearance <= 0:
        raise ValueError("Clearance to cell not guaranteed")
    # Eliminate a support collision for all shims regardless of twist.
    region = np.linalg.norm([f.PT[k][[0, 2]] for k in "mndt"], axis=1)
    if HEX + 5 > min(region.min(), RADII[0] * cos(ANGLE / 2)):
        raise ValueError("Collar too large")
    err = 0
    for j in range(6):
        p = np.array([ENDS[j], ENDS[j] * [1, -1], ENDS[j + 1]])
        q = t[2 * j]
        err = max(
            err,
            np.abs(
                np.linalg.norm(p - p[:, None], axis=-1)
                - np.linalg.norm(q - q[:, None], axis=-1)
            ).max(),
        )
    if err > 1e-8:
        raise ValueError("Gore not developable")
    return {
        "radius_mm": R,
        "volume_l": volume / 1.0e6,
        "surface_m2": area / 1.0e6,
        "min_radial_clearance_mm": clearance,
        "gore_max_error_mm": err,
        "eye_to_cell_mm": NECK,
        "collar_with_allowance_mm": TUBE,
    }


if __name__ == "__main__":
    print(ENDS)
    print(check())
