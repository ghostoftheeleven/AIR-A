"""Free decay on four parallel strings, SI units internally.

The body translates on an arc without pitching. Two translational inertias
are allowed. The small oscillation frequency and dissipation coefficients
are fitted jointly to the measured x(t), with exact forward sensitivities.
"""

from dataclasses import asdict, dataclass
from math import cos, pi, sin, sqrt

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.signal import lombscargle


@dataclass(frozen=True)
class Rig:
    # Apparent mass of the weighed assembly with markers, excluding strings.
    mass_g: float
    length_mm: float
    gravity: float = 9.80665
    cords_g: float = 0.0
    # Optional measured excess of a permanently attached support fixture.
    tare_excess_g: float = 0.0
    # Ratio of vertical to horizontal total effective inertia incl. cords.
    ratio: float = 1.0

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("Нечисловые параметры подвеса")
        if (
            min(self.mass_g, self.length_mm) <= 0
            or not 1 <= self.gravity <= 20
            or not 0.15 <= self.ratio <= 8
            or self.cords_g < 0
        ):
            raise ValueError("Проверьте массу, длину, ускорение и отношение инерций")

    @property
    def length(self):
        return self.length_mm / 1000.0

    @property
    def restoring(self):
        return (self.mass_g + self.cords_g / 2.0) * self.gravity / self.length

    def inferred(self, omega):
        """Excess = effective inertia minus measured weight/g and rig correction."""
        return (
            self.restoring / omega**2
            - self.cords_g / 3
            - self.mass_g
            - self.tare_excess_g
        )

    def omega_for(self, excess_g):
        return sqrt(
            self.restoring
            / (self.mass_g + self.cords_g / 3 + self.tare_excess_g + excess_g)
        )


@dataclass(frozen=True)
class Fit:
    rig: Rig
    point: np.ndarray
    t: np.ndarray
    x: np.ndarray
    calc: np.ndarray
    rate: np.ndarray
    jac: np.ndarray
    iterations: int

    @property
    def excess_g(self):
        return self.rig.inferred(self.point[2])

    @property
    def period_s(self):
        return 2 * pi / self.point[2]

    @property
    def rms_mm(self):
        return float(np.mean((self.calc - self.x) ** 2) ** 0.5 * 1000)

    @property
    def residual(self):
        return (self.x - self.calc) * 1000

    @property
    def cycles(self):
        return float(np.ptp(self.t) / self.period_s)

    @property
    def peak(self):
        return float(np.ptp(self.calc) / 2)

    @property
    def resultant_g(self):
        return float(self.rig.restoring / self.point[2] ** 2)

    def flags(self):
        warnings = []
        if self.cycles < 5:
            warnings.append("меньше пяти периодов")
        if self.period_s / np.median(np.diff(self.t)) < 20:
            warnings.append("мало отсчётов за период")
        if np.max(np.diff(self.t)) > 0.08 * self.period_s:
            warnings.append("большой пропуск в записи")
        if self.peak / self.rig.length > 0.15:
            warnings.append("начальный угол велик для упрощённой модели потерь")
        if self.rms_mm > max(1.0, 0.04 * self.peak * 1000):
            warnings.append("невязка велика для измеренной амплитуды")
        if np.mean(abs(self.residual) > max(1.0, 0.03 * self.peak * 1000)) > 0.12:
            warnings.append("слишком много отклонений траектории")
        if self.excess_g < 0:
            warnings.append("отрицательная добавка, проверить длину, часы и опору")
        if max(self.point[3] / 3.0, self.point[4] / 35.0) > 0.995:
            warnings.append("оценка потерь достигла верхнего ограничения")
        if (
            not 0.41 * sqrt(self.rig.gravity / self.rig.length)
            < self.point[2]
            < 1.19 * sqrt(self.rig.gravity / self.rig.length)
        ):
            warnings.append("частота вблизи границы допустимого диапазона")
        return warnings

    def row(self):
        theta0, v0, omega, b, d, center = self.point
        J = self.jac
        n = np.linalg.norm(J, axis=0)
        cond = float(np.linalg.cond(J / np.maximum(n, 1.0e-16)))
        # Dissipative force c1*u + c2*|u|u, along the path.
        c1 = self.resultant_g * 0.001 * b
        c2 = self.resultant_g * 0.001 * d
        return {
            **asdict(self.rig),
            "samples": len(self.t),
            "length_s": float(self.t[-1] - self.t[0]),
            "cycles": self.cycles,
            "peak_approx_mm": self.peak * 1.0e3,
            "theta0_deg": float(np.degrees(theta0)),
            "start_rad_s": float(v0),
            "undamped_period_s": float(self.period_s),
            "omega_s": float(omega),
            "center_mm": float(center * 1.0e3),
            "damp_linear_s": float(b),
            "damp_quadratic_m": float(d),
            "linear_Ns_m": float(c1),
            "quadratic_kg_m": float(c2),
            "loss_mN_at_100_mm_s": float(1000 * (0.1 * c1 + 0.01 * c2)),
            "peak_observed_speed_mm_s": float(
                np.max(np.abs(self.rate)) * self.rig.length_mm
            ),
            "horizontal_inertia_g": float(self.resultant_g - self.rig.cords_g / 3),
            "excess_g": float(self.excess_g),
            "rms_mm": self.rms_mm,
            "resid_p95_mm": float(np.percentile(abs(self.residual), 95)),
            "iterations": self.iterations,
            "scaled_condition": cond if np.isfinite(cond) else None,
            "flags": self.flags(),
        }


def integrate(ts, rig, params, derivatives=False):
    """Params are theta0, rate0, omega0, b/m, d/m and camera origin in m."""
    theta0, rate0, omega, b, d, origin = map(float, params)
    delta = rig.ratio - 1
    L = rig.length
    y0 = np.zeros(12 if derivatives else 2)
    y0[:2] = theta0, rate0
    if derivatives:
        y0[2] = 1.0
        y0[8] = 1.0

    def rhs(_, state):
        q, v = state[:2]
        s, c = sin(q), cos(q)
        D = 1.0 + delta * s * s
        acc = (-(omega**2) * s - b * v - d * L * v * abs(v) - delta * s * c * v * v) / D
        if not derivatives:
            return [v, acc]
        d_a = (
            -(omega**2) * c - delta * (c * c - s * s) * v * v - 2 * delta * s * c * acc
        ) / D
        d_v = (-b - 2 * d * L * abs(v) - 2 * delta * s * c * v) / D
        dz = np.empty_like(state)
        dz[:2] = v, acc
        dz[2:7] = state[7:12]
        dz[7:12] = d_a * state[2:7] + d_v * state[7:12]
        dz[9] -= 2 * omega * s / D
        dz[10] -= v / D
        dz[11] -= L * v * abs(v) / D
        return dz

    sol = solve_ivp(
        rhs,
        (float(ts[0]), float(ts[-1])),
        y0,
        method="DOP853",
        t_eval=ts,
        rtol=2.0e-8,
        atol=2.0e-10,
        max_step=pi / (10 * omega),
    )
    if not sol.success or len(sol.t) != len(ts):
        raise ArithmeticError("Не удалось проинтегрировать движение")
    q, v = sol.y[:2]
    pred = origin + L * np.sin(q)
    if not derivatives:
        return pred, v
    J = np.column_stack(((L * np.cos(q) * sol.y[2:7]).T, np.ones_like(pred)))
    return pred, v, J


def initial(ts, x, rig):
    nominal = sqrt(rig.gravity / rig.length)
    if 1.2 * nominal * np.ptp(ts) / (2 * pi) < 2.5:
        raise ValueError("Слишком короткий фрагмент для оценки периода")
    # Robust initialization only. The solver sees every raw observation.
    y = median_filter(x, size=3, mode="nearest")
    center = float(np.median(y))
    amp = 0.5 * float(np.ptp(np.percentile(y, [1, 99])))
    if amp < 0.001:
        raise ValueError("Размах менее 2 мм")
    if amp > 0.27 * rig.length:
        raise ValueError("Проверьте масштаб метки и длину подвеса")
    grid = np.linspace(
        0.4 * nominal, 1.2 * nominal, max(122, int(np.ptp(ts) * nominal * 2.0))
    )
    sub = np.s_[:: max(1, len(ts) // 900)]
    signal = np.clip(y - center, -amp * 1.5, amp * 1.5)
    w = grid[np.argmax(lombscargle(ts[sub], signal[sub], grid))]
    coeff = np.column_stack((np.cos(w * ts), np.sin(w * ts), np.ones_like(ts)))
    a, c, off = np.linalg.lstsq(coeff, signal, rcond=None)[0]
    start = ts < 1.6 * 2 * pi / w
    a1, c1, _ = np.linalg.lstsq(coeff[start], signal[start], rcond=None)[0]
    if np.hypot(a1, c1) > 1.5 * np.hypot(a, c):
        a, c = a1, c1
    q = np.arcsin(np.clip(a / rig.length, -0.25, 0.25))
    v = c * w / (rig.length * np.cos(q))
    return np.array([q, v, w, 0.07, 0.45, off + center])


def fit(time_s, x_mm, rig, sigma_mm=0.35, guess=None):
    """Fit one uninterrupted free-decay record. Timestamp zero is arbitrary."""
    ts = np.asarray(time_s, dtype=float)
    x = np.asarray(x_mm, dtype=float) * 0.001
    if x.ndim != 1 or x.shape != ts.shape or len(ts) < 50:
        raise ValueError("Нужно от 50 пар времени и координаты")
    if not (
        np.all(np.isfinite(ts))
        and np.all(np.isfinite(x))
        and np.all(np.diff(ts) > 0)
        and np.isfinite(sigma_mm)
        and sigma_mm > 0
    ):
        raise ValueError("Нужны конечные координаты и строго возрастающее время")
    ts = ts - ts[0]
    omega = sqrt(rig.gravity / rig.length)
    if ts[-1] > 100 * 2 * pi / omega:
        raise ValueError("Выберите фрагмент свободного движения короче 100 периодов")
    p0 = initial(ts, x, rig) if guess is None else np.asarray(guess)
    diff = np.median(x)
    limits = (
        [-0.32, -omega * 0.45, 0.4 * omega, 0.0, 0.0, diff - 0.35 * rig.length],
        [0.32, omega * 0.45, 1.2 * omega, 3.0, 35.0, diff + 0.35 * rig.length],
    )
    p0 = np.clip(p0, limits[0], limits[1])
    last = None

    def evaluate(point):
        nonlocal last
        if last is None or not np.array_equal(last[0], point):
            last = point.copy(), integrate(ts, rig, point, True)
        return last[1]

    result = least_squares(
        lambda y: (evaluate(y)[0] - x) * 1000,
        p0,
        jac=lambda y: evaluate(y)[2] * 1000,
        bounds=limits,
        x_scale="jac",
        loss="soft_l1",
        f_scale=sigma_mm,
        max_nfev=80,
        ftol=2.0e-8,
        xtol=2.0e-8,
        gtol=2.0e-8,
    )
    if not result.success:
        raise ArithmeticError("Нет устойчивой подгонки к затуханию")
    calc, v, J = evaluate(result.x)
    obs = Fit(rig, result.x, ts, x, calc, v, J, result.nfev)
    if obs.cycles < 2.5:
        raise ValueError("В выбранном фрагменте меньше 2,5 периода")
    return obs
