"""Passive air exchange implied by the thin-sheet potential-flow solution.

An inviscid velocity field is a diagnostic of the assumptions. The high
speed of a stream through a sharp opening would invalidate its loss-free
approximation. No evaluation of edge maxima or sound levels is attempted.
"""

import ctypes
from argparse import ArgumentParser
from functools import lru_cache
from math import pi, sqrt
from pathlib import Path

import numpy as np

from prototype import layout as b
from prototype.series import write_table
from research import shell as s

from . import added as a
from . import apertures as ap
from . import sheets
import itertools


@lru_cache(maxsize=1)
def kernel():
    routine = a.compiled_library().sheet_velocity
    v = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    routine.argtypes = [ctypes.c_int] * 3 + [v] * 4
    routine.restype = ctypes.c_int
    return routine


def field(vertices, faces, phi, targets):
    """Velocity basis, each target and each unit excitation. All six modes."""
    if phi.shape != (len(vertices), 6):
        raise ValueError("Expected six excitations")
    tri = vertices[faces]
    area = a.geometry(tri)[2]
    # The surface vortex vector is grad_s(mu) x n, with mu = inner minus outer potential.
    operators = sheets.curls(tri, faces, area, len(vertices))
    gamma = -np.stack([op @ phi for op in operators], axis=2)
    full_strength = []
    for sign, parity in zip(a.SIGNS, a.PARITY):
        full_strength.append(
            gamma * np.prod(sign) * sign[None, None, :] * parity[None, :, None]
        )
    vorticity = np.ascontiguousarray(np.concatenate(full_strength))
    patches = np.ascontiguousarray(a.full(tri))
    targets = np.ascontiguousarray(targets, dtype=float)
    if targets.shape != (len(targets), 3) or not np.all(np.isfinite(targets)):
        raise ValueError("Need finite 3-D targets")
    results = np.zeros((len(targets), 6, 3))
    err = kernel()(len(patches), 6, len(targets), patches, vorticity, targets, results)
    if err or not np.isfinite(results).all():
        raise ValueError("Probe at or near a sheet edge", err)
    return results


def relative(vertices, faces, phi, targets):
    rest = field(vertices, faces, phi, targets)
    rest[:, :3] -= np.eye(3)[None, :, :]
    rest[:, 3:] -= np.cross(np.eye(3)[None, :, :], targets[:, None, :])
    return rest


def probes(case, sub=4):
    """Midpoints of open rectangles plus interior points of triangular reliefs."""
    if sub < 1:
        raise ValueError("Sampling")
    points = []
    areas = []
    normals = []
    roles = []
    for side in ("face", "flank"):
        start, end, _cover, cuts = ap.places(side, case.extra, case.mount)
        dist = np.linalg.norm(end - start)
        h = start[2]
        n = (
            np.cross([0.0, 0.0, 1.0], end - start)
            / dist
            * (1.0 if side == "face" else -1.0)
        )
        midpoint = (b.Sector().port(side).margins[0] + b.FRAME_W / 2) * 0.001
        bounds = [0.0, *cuts, 1.0]
        for lo, hi in itertools.pairwise(bounds):
            middle = 0.5 * (lo + hi) * dist
            if (
                case.mount.startswith("idle")
                and abs(middle - midpoint) < 0.001 * b.FRAME_W / 2
            ):
                continue
            if case.mount == "idle_plus_tip" and dist - middle < 0.02:
                continue
            if (
                case.mount == "mouth"
                and abs(middle - midpoint) > 0.001 * b.ACTIVE_W / 2
            ):
                continue
            if case.mount == "solid":
                continue
            count = max(2, round(dist * (hi - lo) / h * sub * 0.5))
            for u in lo + (hi - lo) * (np.arange(count) + 0.5) / count:
                for z in h * (np.arange(sub) + 0.5) / sub:
                    p = start + (end - start) * u
                    p[2] = z
                    points.append(p)
                    normals.append(n)
                    areas.append((hi - lo) * dist * h / (count * sub))
                    roles.append(side)
    if case.hole_fraction:
        for role, *v in s.triangles():
            if role not in case.zones:
                continue
            tri = np.array(v) * 0.675
            if tri.mean(axis=0).min() <= 0:
                continue
            tri[:, 2] += np.sign(tri[:, 2]) * case.extra * 0.001
            hole = tri.mean(axis=0) + (tri - tri.mean(axis=0)) * sqrt(
                case.hole_fraction
            )
            divided = a.divide(hole[None], sub * 2)
            centre, normal, area, _ = a.geometry(divided)
            points.extend(centre)
            normals.extend(normal)
            areas.extend(area)
            roles.extend([role] * len(area))
    return np.array(points), np.array(normals), np.array(areas), np.array(roles)


def percentile(values, weights, fraction):
    ii = values.argsort()
    return float(
        values[ii][np.searchsorted(weights[ii].cumsum(), fraction * weights.sum())]
    )


def through(case, data, sub=4):
    x, n, area, role = probes(case, sub)
    if not len(x):
        raise ValueError("No opening")
    total = 8 * area.sum()
    expected = 8 * (
        a.geometry(a.octant(travel=case.extra * 0.001))[2].sum()
        - a.geometry(case.raw())[2].sum()
    )
    if abs(total - expected) > 1.0e-9:
        raise ValueError("Open area mismatch")
    v = relative(data["vertices"], data["faces"], data["phi"], x)
    normal = np.einsum("qij,qj->qi", v, n)
    # Mirror the n dot v response in the other seven octants.
    nfull = (a.PARITY[:, None, :] * normal[None, :, :]).reshape(-1, 6)
    parts = np.tile(role, 8)
    weights = np.tile(area, 8)
    out = []
    states = {
        "unit_side": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "unit_height": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        "orbit12": [1.2 * 2 * pi / 12, 0.0, 0.0, 0.0, 0.0, -2 * pi / 12],
        "orbit24": [1.2 * 2 * pi / 24, 0.0, 0.0, 0.0, 0.0, -2 * pi / 24],
        "rise_0.2": [0.0, 0.0, 0.20, 0.0, 0.0, 0.0],
    }
    for key, u in states.items():
        speed = nfull @ u
        for part in ["all", *np.unique(role)]:
            use = np.ones(len(parts), bool) if part == "all" else parts == part
            q = speed[use]
            da = weights[use]
            net = q @ da
            through = abs(q) @ da
            if abs(net) > 1.0e-10:
                raise ArithmeticError("Symmetry failure")
            out.append(
                {
                    "shape": case.name,
                    "sub": sub,
                    "scenario": key,
                    "surface": str(part),
                    "probes": len(q),
                    "open_m2": float(da.sum()),
                    "gross_L_s": float(0.5 * through * 1000),
                    "average_abs_ms": float(through / da.sum()),
                    "median_abs_ms": percentile(abs(q), da, 0.5),
                    "p90_abs_ms": percentile(abs(q), da, 0.90),
                }
            )
    return out, {"points": x, "normal": n, "basis": normal, "role": role, "area": area}


def run(folder):
    root = folder / "exchange"
    root.mkdir(exist_ok=True, parents=True)
    records = []
    for group, n, names in [
        ("port", 23, ["clear_0", "idle_0", "mouth_0", "idle_10"]),
        ("relief", 21, ["side_4", "back_4", "top_4", "hidden_04", "hidden_16"]),
    ]:
        cases = {v.name: v for v, level in ap.study(group) if level == n}
        for name in names:
            key = f"{name}_n{n}"
            with np.load(folder / group / (key + ".npz"), allow_pickle=False) as data:
                for sub in (2, 4, 8):
                    rows, basis = through(cases[name], data, sub)
                    records.extend(rows)
                    np.savez_compressed(root / (key + f"_s{sub}.npz"), **basis)
                    print(name, sub, "probes", len(basis["points"]), flush=True)
                    write_table(root / "summary.csv", records)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("output/bench/sheets"))
    run(cli.parse_args().out)
