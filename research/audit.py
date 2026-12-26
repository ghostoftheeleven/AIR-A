"""Independent dynamic, allocation and discretized planner audits."""

import math as m
from dataclasses import replace
from random import Random

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from research.arc_planner import constraints, controls
from research.flight_limits import Sphere
from research.maneuvers import Route, time_limit
from research.propulsion import Ring
from research.study import pilot
from research.turns import bearing


def run():
    rng = Random(127)
    alloc = []
    for rev in [0, 0.5, 1.0]:
        for i in range(60):
            ring = Ring(reverse_ratio=rev)
            a = rng.uniform(-m.pi, m.pi)
            f = [rng.uniform(-1, 1) for _ in range(2)] + [rng.uniform(-0.02, 0.02)]
            n = np.arange(4)
            angs = a + n * m.pi / 2
            sgn = (-1.0) ** n
            mat = np.column_stack(
                [np.vstack((-np.sin(angs) * sgn, np.cos(angs) * sgn, sgn * ring.arm)), np.zeros(3)]
            )
            c = np.array([0, 0, 0, 0, 1.0])
            lhs = np.vstack((np.c_[np.eye(4), -np.ones(4)], np.c_[-np.eye(4), -np.full(4, rev)]))
            res = linprog(c, A_ub=lhs, b_ub=np.zeros(8), A_eq=mat, b_eq=f, bounds=(None, None))
            assert res.success
            cap, q = ring.split(*f, a)
            alloc.append(abs(cap - res.fun))
            assert max(abs(j - k) for j, k in zip(ring.combine(q, a), f)) < 1e-8
    print("Allocation LP 180 max discrepancy", max(alloc))
    assert max(alloc) < 1e-8
    # Time lower limit verified with a separate IVP in physical time.
    worst = 0
    for d in [40, 60, 74]:
        for cd in [0.47, 0.80, 1.05]:
            b = Sphere(d, cd=cd)
            for alpha in [20, 90, 137, 180, 360]:
                for R in [0.8, 1.2, 1.8]:
                    F = 0.18
                    tm, vp, q = time_limit(b, R, alpha, F)
                    # Integrate physical distance ODE with forward thrust, then switch to braking.
                    length = R * m.radians(alpha)
                    M = b.effective_kg

                    def at_switch(t, y):
                        return y[0] - q * length

                    at_switch.terminal = True

                    def at_stop(t, y):
                        return y[1]

                    at_stop.terminal = True

                    def rhs(s):
                        return lambda t, y: (
                            y[1],
                            (s * m.sqrt(max(0, F**2 - (M * y[1] ** 2 / R) ** 2)) - b.drag(y[1]))
                            / M,
                        )

                    pre = solve_ivp(
                        rhs(1),
                        (0.0, tm * 1.5),
                        [0.0, 0.0],
                        events=at_switch,
                        rtol=1e-10,
                        atol=1e-11,
                    )
                    post = solve_ivp(
                        rhs(-1),
                        (pre.t[-1], tm * 1.5),
                        pre.y[:, -1],
                        events=at_stop,
                        rtol=1e-10,
                        atol=1e-11,
                    )
                    worst = max(
                        worst,
                        abs(post.t[-1] - tm),
                        abs(post.y[0, -1] - length),
                        abs(pre.y[1, -1] - vp),
                    )
    print("Force-limited arc ODE 135 max discrepancy (s,m or m/s)", worst)
    assert worst < 1e-5

    # At z_i = speed^2, the sum of transit times is convex in the *interior*
    # points z_1,...,z_(n-1). Linearize there and find the minimum tangent
    # over all feasible speeds. The difference bounds the cost suboptimality of
    # this particular discrete plan prior to smoothing. It is not a continuous
    # optimality certificate and says nothing about the real plant.
    gaps = []
    for angle in (90, 180, 360):
        for track, offset in ((False, 45.0), (True, 45.0), (True, bearing(pilot()[0], 1.2))):
            for ratio in (0.0, 0.6):
                b, ring = pilot(angle=offset, reverse=ratio)
                ring = replace(ring, tracks=track)
                n = 480
                delta = m.radians(angle) / n
                speed2 = np.array(controls(b, Route(angle=angle), ring, n))
                speed = np.sqrt(speed2)
                grad = -delta / (speed[1:] + speed[:-1]) ** 2
                c = (grad[:-1] + grad[1:]) / speed[1:-1]
                coefficients = []
                for j in range(n):
                    coefficients.extend(constraints(b, 1.2, ring, (j + 0.5) * delta, delta))
                rows = np.repeat(np.arange(n * 12), 2)
                cols = rows // 12 + np.tile(np.arange(2), n * 12)
                matrix = coo_matrix(
                    (np.ravel(coefficients), (rows, cols)), (n * 12, n + 1)
                ).tocsr()[:, 1:-1]
                x = speed2[1:-1]
                assert min(x) > 0 and max(matrix @ x) <= 1 + 1e-8
                result = linprog(
                    c,
                    A_ub=matrix,
                    b_ub=np.ones(n * 12),
                    options=dict(
                        dual_feasibility_tolerance=1e-9, primal_feasibility_tolerance=1e-9
                    ),
                )
                assert result.success
                gaps.append(c @ x - result.fun)
    print("Discrete 480-step plans, 18 cases. Largest linearized gap (s)", max(gaps))
    assert max(gaps) < 1.0e-7


if __name__ == "__main__":
    run()
