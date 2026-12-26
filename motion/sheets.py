"""Both sides of the decorative skin in a single potential-flow domain.

Variational P1 Galerkin discretization of the hypersingular Laplace operator
on open and closed, orientable triangular sheets. The unknown is the jump of
the velocity potential across each sheet. Enforce zero jump on all exposed
edges. Include the centre cell as a separate closed surface. The interior of
a closed component contributes fictitious *air* kinetic energy to the answer,
which must be accounted for explicitly in the mechanics.
"""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
from math import pi

import numpy as np
from scipy.linalg import solve
from scipy.sparse import coo_matrix
from scipy.spatial import Delaunay

from research import shell as s

from . import added as a

# Parity characters in the reflection group x=1, y=2, z=4.
ODD = (1, 2, 4, 6, 5, 3)
CURL = (6, 5, 3)
OPENINGS = ("front_slot", "side_slot")
RADIUS = 0.3915 * 0.9 ** (1 / 3)


@lru_cache(maxsize=16)
def rule(order):
    """Interior quadrature normalized over a triangle. Degree 1, 2 or 5."""
    if order == 1:
        return np.array([[1 / 3] * 3]), np.ones(1)
    if order == 2:
        return np.eye(3) * 0.5 + 1 / 6, np.full(3, 1 / 3)
    if order == 5:
        points = [[1 / 3] * 3]
        weights = [0.225]
        for j in (1.0, -1.0):
            r = (6 + j * np.sqrt(15.0)) / 21.0
            points.extend(np.eye(3) * (1.0 - 3 * r) + r)
            weights.extend([(155.0 + j * np.sqrt(15.0)) / 1200.0] * 3)
        return np.array(points), np.array(weights)
    # Product quadrature on a square mapped to the triangle. More expensive,
    # for sensitivity checks. order=8,10,... chooses five, six,... points/axis.
    if not 6 <= order <= 20:
        raise ValueError("Select 1, 2, 5 or 6–20")
    x, w = np.polynomial.legendre.leggauss((order + 3) // 2)
    x = 0.5 * (1 + x)
    u, v = np.meshgrid(x, x)
    pts = np.stack([1.0 - u, u * (1.0 - v), u * v], axis=2).reshape(-1, 3)
    weights = 0.5 * np.outer(w, w) * u
    return pts, weights.ravel()


@lru_cache(maxsize=1)
def kernel():
    routine = a.compiled_library().galerkin_layer
    v = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    routine.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, v, v, v, v, v]
    routine.restype = ctypes.c_int
    return routine


def connectivity(vertices, planes=0):
    """Return unique nodes, local cell-to-node map, boundary flags and free edges.

    A pair on a reflection plane is an interior edge unless that symmetry
    plane itself contains the entire sheet, as for the test disc.
    """
    pts, idx = np.unique(
        np.round(vertices.reshape(-1, 3), 11), axis=0, return_inverse=True
    )
    faces = idx.reshape(-1, 3)
    edges = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
    if np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError("Collapsed edge")
    if len(np.unique(edges, axis=0)) != len(edges):
        raise ValueError("Overlapping or misoriented panels")
    unique, multiplicity = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if np.any(multiplicity > 2):
        raise ValueError("Nonmanifold sheet")
    exposed = unique[multiplicity == 1]
    planes_of_node = (np.abs(pts) < 1.0e-10) @ np.array([1, 2, 4])
    if not np.all((planes_of_node & planes) == planes):
        raise ValueError("Mesh not contained in selected plane")
    middle = (
        planes_of_node[exposed[:, 0]] & planes_of_node[exposed[:, 1]] & (7 ^ planes)
    )
    exposed = exposed[middle == 0]
    boundary = np.zeros(len(pts), bool)
    boundary[exposed.ravel()] = True
    return pts, faces, planes_of_node, boundary, exposed


def curls(vertices, faces, area, nodes):
    # For local hat function at a, n x grad(lambda_a) is in the direction
    # b-c divided by twice the area. A global sign cancels from the bilinear form.
    vertex_curl = (np.roll(vertices, -1, axis=1) - np.roll(vertices, 1, axis=1)) / (
        2 * area[:, None, None]
    )
    rows = np.repeat(np.arange(len(vertices)), 3)
    data = vertex_curl.reshape(-1, 3)
    return [
        coo_matrix(
            (data[:, i], (rows, faces.ravel())), shape=(len(vertices), nodes)
        ).tocsr()
        for i in range(3)
    ]


def integrate_flux(vertices, normal, area, faces, nodes):
    # q = n dot V + (r x n) dot omega. Exact P1 mass matrix on triangles.
    q = np.concatenate(
        [
            np.broadcast_to(normal[:, None, :], vertices.shape),
            np.cross(vertices, normal[:, None, :]),
        ],
        axis=2,
    )
    part = (q + q.sum(axis=1, keepdims=True)) * area[:, None, None] / 12
    loads = np.zeros((nodes, 6))
    np.add.at(loads, faces.ravel(), part.reshape(-1, 6))
    return loads


def layer(vertices, area, order, planes, max_mb):
    n = len(vertices)
    if 8 * 8 * n * n > max_mb * 1.0e6:
        raise ValueError(
            f"{n} panels/octant exceed the selected budget for dense kernels"
        )
    rule_pts, w = rule(order)
    samples = np.ascontiguousarray(rule_pts @ vertices)
    blocks = np.empty((8, n, n), dtype=float)
    status = kernel()(n, len(w), planes, vertices, area, samples, w, blocks)
    if status:
        raise ArithmeticError("Single-layer integral failed")
    # The potential integral over the source is analytic. Averaging the
    # transposed pair restores exact reciprocity for even and odd blocks.
    asym = 0.0
    for block in blocks:
        asym = max(asym, float(np.linalg.norm(block - block.T) / np.linalg.norm(block)))
        block[:] = 0.5 * (block + block.T)
    return blocks, asym


@dataclass
class SheetSolution:
    inertia: np.ndarray
    area: float
    boundary: float
    panels: int
    dofs: tuple
    asymmetry: float
    residual: float
    phi: np.ndarray
    loads: np.ndarray
    nodes: np.ndarray
    faces: np.ndarray


def mass(vertices, order=5, planes=0, which=(0, 1, 2, 3, 4, 5), rho=a.RHO, max_mb=570):
    if planes not in (0, 1, 2, 4):
        raise ValueError("Use full octant or a single coordinate sheet")
    if (
        not which
        or len(set(which)) != len(which)
        or min(which) < 0
        or max(which) > 5
        or rho <= 0
    ):
        raise ValueError("Invalid mode or density")
    vertices = np.ascontiguousarray(vertices, dtype=float)
    if not np.all(np.isfinite(vertices)) or np.min(vertices) < -1.0e-10:
        raise ValueError("Invalid octant")
    pts, faces, sym, boundary, edges = connectivity(vertices, planes)
    nodes = len(pts)
    _, normal, area, _ = a.geometry(vertices)
    mult = 4 if planes else 8
    edge_length = mult * float(np.sum(a.norms(pts[edges[:, 1]] - pts[edges[:, 0]])))
    load = integrate_flux(vertices, normal, area, faces, nodes)
    curl = curls(vertices, faces, area, nodes)
    blocks, error = layer(vertices, area, order, planes, max_mb)
    inertia = []
    phi = np.zeros((nodes, len(which)))
    counts = []
    residual = []
    for col, d in enumerate(which):
        mask = ODD[d] & (7 ^ planes)
        free = (~boundary) & ((sym & mask) == 0)
        counts.append(int(free.sum()))
        rhs = load[free, d]
        if len(rhs) == 0 or not np.any(abs(rhs) > 1.0e-19):
            inertia.append(0.0)
            residual.append(0.0)
            continue
        system = np.zeros((len(rhs), len(rhs)))
        for c, bit in zip(curl, CURL):
            g = c[:, free]
            # For a reflected scalar jump sigma, n cross grad transforms
            # as sigma * det(R) R times the unreflected surface curl.
            H = blocks[mask ^ bit]
            system += g.T @ (g.T @ H).T
        u = solve(system, rhs, assume_a="pos")
        res = np.linalg.norm(system @ u - rhs) / np.linalg.norm(rhs)
        if res > 1.0e-7:
            raise ArithmeticError("Large residual in sheet equation")
        residual.append(float(res))
        phi[free, col] = u
        inertia.append(float(mult * rho * (rhs @ u)))
    return SheetSolution(
        np.array(inertia),
        float(area.sum()) * mult,
        edge_length,
        mult * len(area),
        tuple(counts),
        error,
        max(residual),
        phi,
        load[:, which],
        pts,
        faces,
    )


def disk(n, radius=1.0):
    """Quarter-disc in z=0. Only x and y reflections should be applied."""
    if n < 2 or radius <= 0:
        raise ValueError("Invalid disk")
    pts = [(0.0, 0.0)]
    for j in range(1, n + 1):
        m = max(1, round(pi * j / 2))
        t = np.linspace(0, pi / 2, m + 1)
        pts.extend(j * radius / n * np.column_stack((np.cos(t), np.sin(t))))
    coords = np.array(pts)
    return np.c_[coords, np.zeros(len(pts))][Delaunay(coords).simplices]


def skin(
    n=4, method="graded", travel=0.0, span=1.35, omit=OPENINGS, scale=(1.0, 1.0, 1.0)
):
    raw = np.array([v[1:] for v in s.triangles() if v[0] not in omit]) * span / 2
    raw = raw[raw.mean(axis=1).min(axis=1) > 0].copy()
    raw[:, :, 2] += np.sign(raw[:, :, 2]) * travel
    raw *= np.asarray(scale)
    if method == "regular":
        return a.regular(raw, span / (2 * n))
    if method in ("flat", "graded"):
        return a.divide(raw, n, 1.4 if method == "graded" else 1.0)
    raise ValueError("Unknown discretization")


def with_cell(
    n, gas_n, method="graded", omit=OPENINGS, travel=0.0, span=1.35, gas_radius=RADIUS
):
    body = skin(n, method, travel, span, omit)
    if not gas_n:
        return body
    sphere = a.ellipsoid((gas_radius,) * 3, gas_n)
    a.validate(sphere)
    # A basic collision screen for the sphere and nearest ideal skin point.
    if min(s.point_triangle_distance((0, 0, 0), *tri) for tri in body) < gas_radius:
        raise ValueError("Gas sphere does not fit")
    return np.concatenate([body, sphere])
