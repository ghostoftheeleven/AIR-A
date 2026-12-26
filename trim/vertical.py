"""Unpowered or externally forced vertical motion close to a neutral equilibrium.

The sheet solver already includes the neutral mass of gas + aircraft in
translation. Do not add a second copy of this mass. Up is positive. SI units.
"""

from dataclasses import dataclass
from math import acosh, copysign, exp, expm1, log, log1p, sqrt

from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from research.flight_limits import G

from .gas import CELL_VOLUME, Charge, Room, check


@dataclass(frozen=True)
class Body:
    mz: float = 1.215473154  # sheets/port idle_0_n23
    area: float = 1.046117  # planform, nominal projected area
    cd: float = 0.8  # sensitivity assumption, not measured
    rho: float = Room().rho

    def __post_init__(self):
        check(*vars(self).values())
        if min(vars(self).values()) <= 0:
            raise ValueError("Positive mass, area, Cd and air density required")

    @property
    def k(self):
        return 0.5 * self.rho * self.cd * self.area

    def time(self, ballast, distance=0.1):
        """Time to absolute displacement from rest. Uniform still air."""
        check(ballast, distance)
        if distance < 0:
            raise ValueError("Expected distance >= 0")
        if distance == 0:
            return 0.0
        if not ballast:
            return float("inf")
        return (
            self.mz
            * acosh(exp(self.k * distance / self.mz))
            / sqrt(self.k * G * abs(ballast))
        )

    def tolerance(self, seconds, distance=0.1):
        check(seconds)
        if seconds <= 0:
            raise ValueError("Expected time > 0")
        return (self.time(1.0, distance) / seconds) ** 2

    def shift(self, ballast, seconds):
        """Signed displacement from rest at constant *upward* excess [kg]."""
        check(ballast, seconds)
        if seconds < 0:
            raise ValueError("Time must be nonnegative")
        x = sqrt(self.k * G * abs(ballast)) * seconds / self.mz
        l = (
            log1p(2 * (0.5 * expm1(x)) ** 2 / exp(x))
            if x < 1
            else x + log1p(exp(-2 * x)) - log(2)
        )
        return copysign(self.mz / self.k * l, ballast)

    def draft(self, speed, seconds):
        """Uniform steady vertical air velocity, body held until release at t=0."""
        check(speed, seconds)
        if seconds < 0:
            raise ValueError("Time must be nonnegative")
        a = abs(speed) * seconds
        return copysign(a - self.mz / self.k * log1p(a * self.k / self.mz), speed)

    def max_draft(self, seconds, distance=0.1):
        if not seconds > 0 or not distance >= 0:
            raise ValueError("Invalid bounds")
        return brentq(
            lambda w: self.draft(w, seconds) - distance,
            0,
            (2 * distance + 3 * self.mz / self.k) / seconds,
        )


NOMINAL_ROOM = Room()
NOMINAL_CHARGE = Charge.fill()


@dataclass(frozen=True)
class HeightCase:
    """Small displacements of a freely expanding, sealed charge.

    The air has a prescribed, static linear temperature gradient. The water
    mole fraction is fixed. Local hydrostatic pressure uses a constant-density
    first-order expansion. Heat exchange follows Newton's law. No condensation.
    """

    craft: Body = Body()
    room: Room = NOMINAL_ROOM
    charge: Charge = NOMINAL_CHARGE
    tau: float = 120.0
    gradient: float = 0.0  # K/m
    power: float = 0.0  # step in heat actually deposited in the gas, W
    draft: float = 0.0  # steady vertical air component, m/s
    excess: float = 0.0  # initial excess mass equivalent, kg
    leak: float = 0.0  # equivalent mass loss rate of net support [kg/s]

    def __post_init__(self):
        check(self.tau, self.gradient, self.power, self.draft, self.excess, self.leak)
        if (
            self.tau <= 0
            or self.leak < 0
            or self.charge.volume(self.room) > CELL_VOLUME
        ):
            raise ValueError("Invalid time constant, loss or charge")

    def ambient(self, z):
        return self.room.weather(self.gradient * z, -self.room.rho * G * z)

    def lift(self, t, z, delta):
        at = self.ambient(z)
        state = self.charge.state(at, delta)
        if state.gauge > 1e-6:
            raise ValueError("Envelope no longer slack, restrict this scenario")
        return (
            state.lift - self.charge.state(self.room).lift + self.excess - t * self.leak
        )

    def slope(self, t, state, force=0.0):
        """Return derivatives of z, v, gas minus air temperature."""
        z, v, delta = state
        at = self.ambient(z)
        k = 0.5 * self.craft.cd * self.craft.area * at.rho
        rel = v - self.draft
        acc = (G * self.lift(t, z, delta) + force - k * rel * abs(rel)) / self.craft.mz
        # Quasi-static pressure, time-dependent ideal-gas first law at p=p_air.
        # n Cp dTg = heat + V dp, d(Tg-Ta)/dt = dTg/dt - gradient*v.
        dT = (
            self.power - self.charge.volume(at, delta) * self.room.rho * G * v
        ) / self.charge.cp
        return v, acc, dT - delta / self.tau - self.gradient * v

    def run(
        self, sec=120.0, stop=0.4, initial=(0.0, 0.0, 0.0), force=None, max_step=0.5
    ):
        """Stop at a hypothetical travel limit. This has no floor/ceiling model."""
        check(sec, stop, max_step, *initial)
        if min(sec, stop, max_step) <= 0 or abs(initial[0]) >= stop:
            raise ValueError("Invalid simulation interval or travel")

        def boundary(t, y):
            return stop - abs(y[0])

        boundary.terminal = True

        def rhs(t, y):
            return self.slope(t, y, 0.0 if force is None else force(t, y))

        solution = solve_ivp(
            rhs,
            (0.0, sec),
            initial,
            method="DOP853",
            max_step=max_step,
            rtol=2e-10,
            atol=2e-12,
            dense_output=True,
            events=boundary,
        )
        if not solution.success:
            raise ArithmeticError(solution.message)
        return solution
