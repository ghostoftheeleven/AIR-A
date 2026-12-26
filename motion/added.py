"""Added inertia of a *closed* symmetric surface. Potential flow in infinite air.

We use the exterior Neumann problem, symmetry in the three coordinate planes,
constant triangle panels, collocation at panel centroids, analytic integrated
Laplace kernels and an iterative solve. Dimensions in SI. This is separate
from the actual material mass, gas, enclosed air, drag and acoustic model.
"""

import ctypes
import subprocess
from argparse import ArgumentParser
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import quad
from scipy.sparse.linalg import gmres
from scipy.spatial import Delaunay

from research import shell as s

RHO = s.RHO
SIGNS = np.array(list(product([1.0, -1.0], repeat=3)))
MODES = ("X", "Y", "Z", "RX", "RY", "RZ")
PARITY = np.c_[SIGNS, SIGNS[:, [1, 2, 0]] * SIGNS[:, [2, 0, 1]]]


def norms(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def geometry(vertices):
    a, b, c = np.moveaxis(vertices, 1, 0)
    centers = (a + b + c) / 3
    normal = np.cross(b - a, c - a)
    area = 0.5 * norms(normal)
    if np.min(area) < 1.0e-16:
        raise ValueError("Degenerate panel")
    normal = normal / (2 * area[:, None])
    return centers, normal, area, np.c_[normal, np.cross(centers, normal)].T


@lru_cache(maxsize=32)
def lattice(n, grading):
    if n < 1 or grading < 1:
        raise ValueError("Invalid subdivision")
    indices = {
        (i, j): np.array([n - i - j, i, j], float) / n
        for i in range(n + 1)
        for j in range(n - i + 1)
    }
    triangles = []
    for i in range(n):
        for j in range(n - i):
            a = indices[i, j]
            b = indices[i + 1, j]
            c = indices[i, j + 1]
            triangles.append((a, b, c))
            if i + j < n - 1:
                triangles.append((b, indices[i + 1, j + 1], c))
    grid = np.array(triangles) ** grading
    return grid / grid.sum(axis=2)[:, :, None]


def divide(vertices, n, grading=1.0):
    return np.einsum("qij,tjk->tqik", lattice(n, grading), vertices).reshape(-1, 3, 3)


def regular(vertices, length):
    """Second discretization: near-uniform spatial spacing on each original face.

    Use the same rule for all neighbouring segments. Do not equate equal
    panel counts per face with equal physical resolution.
    """
    if length <= 0:
        raise ValueError("Invalid requested length")
    refinements = []
    for tri in vertices:
        u = tri[1] - tri[0]
        u = u / np.linalg.norm(u)
        w = np.cross(u, tri[2] - tri[0])
        v = np.cross(w / np.linalg.norm(w), u)
        local = np.column_stack(((tri - tri[0]) @ u, (tri - tri[0]) @ v))
        edges = np.roll(local, -1, axis=0) - local
        lengths = norms(edges)
        nodes = []
        for a, b, n in zip(
            local, edges, np.maximum(1, np.round(lengths / length)).astype(int)
        ):
            nodes.extend(a + np.arange(n)[:, None] / n * b)
        # Fill interior only away from edges.
        minimum = local.min(axis=0)
        maximum = local.max(axis=0)
        for j, y in enumerate(
            np.arange(
                minimum[1] + length * sqrt(3) / 2, maximum[1], length * sqrt(3) / 2
            )
        ):
            x = np.arange(minimum[0] + ((j % 2) + 1) * 0.5 * length, maximum[0], length)
            points = np.c_[x, y + np.zeros_like(x)]
            normals = np.column_stack((-edges[:, 1], edges[:, 0])) / lengths[:, None]
            depth = np.einsum("nki,ki->nk", points[:, None, :] - local, normals)
            nodes.extend(points[np.all(depth > 0.59 * length, axis=1)])
        vertices2 = np.asarray(nodes)
        if len(vertices2) == 3:
            refinements.append(tri[None])
            continue
        conn = Delaunay(vertices2).simplices
        pts = tri[0] + vertices2[:, 0, None] * u + vertices2[:, 1, None] * v
        refined = pts[conn]
        a, b, c = np.moveaxis(refined, 1, 0)
        ok = norms(np.cross(b - a, c - a)) > 1.0e-13
        refined = refined[ok]
        if np.any((np.cross(b - a, c - a)[ok] @ w) < 0.0):
            raise ArithmeticError("Bad orientation")
        refinements.append(refined)
    return np.concatenate(refinements)


def octant(span=1.35, travel=0.0, scale=(1.0, 1.0, 1.0)):
    if not span > 0 or travel < 0 or min(scale) <= 0:
        raise ValueError("Invalid body dimensions")
    verts = np.array([v[1:] for v in s.triangles()]) * span / 2
    verts = verts[verts.mean(axis=1).min(axis=1) > 0].copy()
    verts[:, :, 2] += np.sign(verts[:, :, 2]) * travel
    return verts * np.asarray(scale)


def mesh(n=3, span=1.35, travel=0.0, method="flat", scale=(1.0, 1.0, 1.0)):
    raw = octant(span, travel, scale)
    if method == "regular":
        return regular(raw, span / (2 * n))
    if method == "flat":
        return divide(raw, n)
    if method == "graded":
        return divide(raw, n, 1.4)
    raise ValueError(method)


def ellipsoid(axes, n):
    if n < 1 or min(axes) <= 0:
        raise ValueError("Check geometry")
    grid = lattice(n, 1.0)
    return grid / norms(grid)[:, :, None] * np.asarray(axes)


def analytic(axes, rho=RHO):
    """Lamb ellipsoid solution. NACA Report 210. Return kg and kg m²."""
    if min(axes) <= 0 or rho <= 0:
        raise ValueError("Check density and axes")
    x, y, z = d = np.array(axes, dtype=float) ** 2
    abc = sqrt(x * y * z)
    displaced = rho * abc * 4 * pi / 3

    def coefficient(axis):
        integral = quad(
            lambda u: abc / ((u + axis) * sqrt((x + u) * (y + u) * (z + u))),
            0,
            np.inf,
            epsabs=1.0e-12,
            epsrel=2.0e-12,
        )[0]
        return integral

    a = np.array([coefficient(v) for v in d])
    if abs(a.sum() - 2.0) > 1.0e-8:
        raise ArithmeticError("Ellipsoid integration failed")
    out = list(displaced * a / (2 - a))
    for j, k in [(1, 2), (2, 0), (0, 1)]:
        delta = d[j] - d[k]
        factor = a[k] - a[j]
        ratio = (
            0.0
            if abs(delta) < 1.0e-10 * max(d)
            else delta**2 * factor / (2 * delta - (d[j] + d[k]) * factor)
        )
        out.append(displaced * ratio / 5)
    return np.array(out)


def full(vertices):
    return np.concatenate(
        [vertices * r if np.prod(r) > 0 else vertices[:, ::-1] * r for r in SIGNS]
    )


def validate(vertices):
    """Check a symmetric, oriented, watertight triangular surface."""
    if np.min(vertices) < -1.0e-10 or not np.isfinite(vertices).all():
        raise ValueError("Positive octant only")
    if np.min(vertices.mean(axis=1)) <= 0.0:
        raise ValueError("Panel on a symmetry plane")
    tri = full(vertices)
    pts, idx = np.unique(np.round(tri.reshape(-1, 3), 11), axis=0, return_inverse=True)
    faces = idx.reshape(-1, 3)
    edges = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
    ids = edges[:, 0] * len(pts) + edges[:, 1]
    opposite = edges[:, 1] * len(pts) + edges[:, 0]
    if len(np.unique(ids)) != len(ids) or not np.array_equal(
        np.sort(ids), np.sort(opposite)
    ):
        raise ValueError("Open or inconsistently oriented mesh")
    if len(pts) - len(edges) // 2 + len(faces) != 2:
        raise ValueError("Unexpected topology")
    c, n, area, flux = geometry(tri)
    vol = float(np.sum((c * n).sum(axis=1) * area) / 3)
    if vol <= 0 or np.max(abs(flux @ area)) > 1.0e-9:
        raise ValueError("Flux check failed")
    return vol, float(area.sum())


def panel_kernel(target, vertices):
    """Vectorized reference on the full body, S and minus K including 1/(4π).

    No jump term on the diagonal. Used for independent small tests.
    """
    c, n, area, _ = geometry(vertices)
    a = vertices - np.array(target)
    b = np.roll(a, -1, axis=1)
    r = norms(a)
    h = ((c - target) * n).sum(axis=1)
    denom = r.prod(axis=1) + ((a * b).sum(axis=2) * np.roll(r, 1, axis=1)).sum(axis=1)
    angle = 2 * np.arctan2(2 * area * h, denom)
    # The target can be a collocation centroid. The solid-angle jump
    # is represented separately even if subtractive roundoff moves it.
    angle[(np.abs(h) < 2.0e-14 * np.max(r, axis=1)) | np.all(c == target, axis=1)] = 0.0
    edge = b - a
    ln = norms(edge)
    dist = (np.cross(edge, n[:, None, :]) * a).sum(axis=2) / ln
    div = r + np.roll(r, -1, axis=1) - ln
    val = (dist * np.log1p(2 * ln / div)).sum(axis=1) - angle * h
    if np.any(val <= 0) or not np.all(np.isfinite(val)):
        raise ArithmeticError("Single-layer diagonal")
    return val / (4 * pi), angle / (4 * pi)


def direct(vertices, rho=RHO):
    """Full collocation with no assumed parity, for small grids only."""
    centers, _, a, q = geometry(vertices)
    single, angle = np.array([panel_kernel(x, vertices) for x in centers]).transpose(
        1, 0, 2
    )
    if np.max(abs(angle.sum(axis=1) - 0.5)) > 1.0e-10:
        raise ValueError("Open mesh")
    sys = angle + 0.5 * np.eye(len(a))
    phi = np.linalg.solve(sys, -single @ q.T)
    return -rho * (q * a) @ phi


@lru_cache(maxsize=1)
def compiled_library():
    """Compile the shipped numerical kernel in an isolated temporary directory."""
    with TemporaryDirectory(prefix="air-a-panels-") as work:
        lib = Path(work) / "panels.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                "-Wall",
                "-Wextra",
                str(Path(__file__).with_name("panels.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        return ctypes.CDLL(str(lib))


@lru_cache(maxsize=1)
def compiler():
    routine = compiled_library().octant_assembly
    a = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    i = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    routine.argtypes = [ctypes.c_int, ctypes.c_int, i, a, a, a, a, a, a]
    routine.restype = ctypes.c_int
    return routine


@dataclass
class Added:
    mass: np.ndarray
    area: float
    volume: float
    panels: int
    error: float
    residual: float
    iterations: int
    modes: tuple
    potential: np.ndarray


def solve(vertices, rho=RHO, which=(0, 1, 2, 3, 4, 5), max_mb=640):
    if (
        not which
        or len(set(which)) != len(which)
        or min(which) < 0
        or max(which) > 5
        or rho <= 0
    ):
        raise ValueError("Unknown mode or density")
    vertices = np.ascontiguousarray(vertices, dtype=float)
    n = len(vertices)
    if 8 * len(which) * n * n > max_mb * 1.0e6:
        raise ValueError("Split modes to meet memory limit")
    volume, total_area = validate(vertices)
    center, _normal, area, q = geometry(vertices)
    q = np.ascontiguousarray(q[list(which)])
    shift = np.ascontiguousarray(center)
    system = np.zeros((len(which), n, n), dtype=np.float64)
    rhs = np.zeros_like(q)
    error = np.zeros(1)
    status = compiler()(
        n,
        len(which),
        np.ascontiguousarray(which, dtype=np.int32),
        vertices,
        shift,
        q,
        system,
        rhs,
        error,
    )
    if status or error[0] > 2.0e-9:
        raise ArithmeticError(f"Panel quadrature error {error}")
    iterations = []
    residual = []
    potential = []
    for A, b in zip(system, rhs):
        log = []
        phi, info = gmres(
            A,
            b,
            rtol=1.0e-10,
            atol=1.0e-14,
            restart=64,
            maxiter=8,
            callback=log.append,
            callback_type="pr_norm",
        )
        if info:
            raise ArithmeticError(f"GMRES failed {info}")
        iterations.append(len(log))
        residual.append(np.linalg.norm(A @ phi - b) / max(1.0, np.linalg.norm(b)))
        potential.append(phi)
    potential = np.array(potential)
    mass = -rho * 8 * np.sum(q * potential * area, axis=1)
    if np.min(mass) < -1.0e-9 or max(residual) > 1.0e-8:
        raise ArithmeticError("Invalid inertia")
    return Added(
        mass,
        total_area,
        volume,
        8 * n,
        float(error[0]),
        float(max(residual)),
        max(iterations),
        which,
        potential,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description="Constant source and doublet panel estimate")
    cli.add_argument("-n", type=int, default=5)
    cli.add_argument("--mesh", choices=["regular", "flat", "graded"], default="flat")
    cli.add_argument("--test-axes", type=float, nargs=3)
    cli.add_argument("--span", type=float, default=1.35)
    opts = cli.parse_args()
    tri = (
        ellipsoid(opts.test_axes, opts.n)
        if opts.test_axes
        else mesh(opts.n, opts.span, method=opts.mesh)
    )
    result = solve(tri)
    print("panels", result.panels, "volume", result.volume, "error", result.error)
    print("added inertia", result.mass)
    if opts.test_axes:
        print("analytic", analytic(opts.test_axes))
