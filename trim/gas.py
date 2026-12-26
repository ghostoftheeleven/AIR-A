"""Aerostatic model. SI throughout. No pressure limits or hardware control.

The helium-rich charge is sealed. Films are weightless in this module.
A slack bladder displaces its *actual* volume, not that of the decorative skin.
A second air bag is optional, inside the SAME restraining net. The linear
compliance law is a local sensitivity model for a taut net, not a material law.
"""

from dataclasses import dataclass, replace
from math import exp, isfinite, pi, sqrt

from research.flight_limits import AIR_M, HE_M, R

WATER_M = 0.01801528
CELL_D = 0.783
CELL_VOLUME = pi * CELL_D**3 / 6


def check(*values):
    if not all(map(isfinite, values)):
        raise ValueError("Non-finite input")


@dataclass(frozen=True)
class Room:
    """Picard et al. CIPM-2007, appendix 1 and 2, using modern R. CO2 = 400 ppm."""

    t: float = 20.0  # Celsius
    p: float = 101325.0
    rh: float = 0.50

    def __post_init__(self):
        if not (15 <= self.t <= 27 and 60000 <= self.p <= 110000 and 0 <= self.rh <= 1):
            raise ValueError("Expected 15..27 °C, 60000..110000 Pa, RH 0..1")

    @property
    def T(self):
        return 273.15 + self.t

    @property
    def saturated(self):
        T = self.T
        f = 1.00062 + 3.14e-8 * self.p + 5.6e-7 * self.t**2
        return (
            f
            * exp(1.2378847e-5 * T * T - 0.019121316 * T + 33.93711047 - 6343.1645 / T)
            / self.p
        )

    @property
    def xv(self):
        return self.rh * self.saturated

    @property
    def z(self):
        t, w, v = self.t, self.p / self.T, self.xv
        return (
            1
            - w
            * (
                1.58123e-6
                - 2.9331e-8 * t
                + 1.1043e-10 * t * t
                + (5.707e-6 - 2.051e-8 * t) * v
                + (1.9898e-4 - 2.376e-6 * t) * v**2
            )
            + w * w * (1.83e-11 - 0.765e-8 * v * v)
        )

    @property
    def molar_mass(self):
        return AIR_M * (1 - self.xv) + WATER_M * self.xv

    @property
    def rho(self):
        return self.p * self.molar_mass / (self.z * R * self.T)

    def weather(self, dt=0.0, dp=0.0):
        """Keep the mole fraction of water fixed unless condensation would occur."""
        other = replace(self, t=self.t + dt, p=self.p + dp)
        return replace(other, rh=self.xv / other.saturated)


@dataclass(frozen=True)
class State:
    gauge: float
    # Volume and displaced air incl. ballonet, after compression
    volume: float
    displaced: float
    gas: float
    air: float
    headroom: float

    @property
    def lift(self):
        """Buoyant mass available to support all dry items [kg]."""
        return self.displaced - self.gas - self.air


@dataclass(frozen=True)
class Charge:
    """Ideal mixture. He proportion by moles, remainder dry air."""

    moles: float
    he: float

    def __post_init__(self):
        check(self.moles, self.he)
        if self.moles <= 0 or not 0 <= self.he <= 1:
            raise ValueError("Invalid charge")

    @classmethod
    def fill(cls, room=Room(), volume=0.9 * CELL_VOLUME, he=0.95):
        return cls(room.p * volume / (R * room.T), he)

    @property
    def mass(self):
        return self.moles * (HE_M * self.he + AIR_M * (1 - self.he))

    @property
    def cp(self):
        """Heat capacity of the charge at constant pressure [J/K]."""
        return self.moles * (3.5 - self.he) * R

    @property
    def gamma(self):
        return self.cp / (self.cp - self.moles * R)

    def volume(self, room=Room(), delta=0.0):
        """Free gas volume at ambient pressure, gas-to-air temperature offset delta."""
        check(delta)
        if room.T + delta <= 0:
            raise ValueError("Absolute temperature must be positive")
        return self.moles * R * (room.T + delta) / room.p

    def state(self, room=Room(), delta=0.0, air=0.0, cap=CELL_VOLUME, compliance=0.0):
        """Quasi-static at local room conditions. Air mass [kg] taken from that room.

        Ballonet air at room temperature, Z held at ambient value as pressure
        changes. If comparing different rooms, air in the ballonet is assumed
        to have been exchanged with the local air at the same mass.
        """
        check(air, cap, compliance)
        if air < 0 or cap <= 0 or compliance < 0:
            raise ValueError("Invalid volume, compliance or ballonet mass")
        free = self.volume(room, delta) + air / room.rho
        # y = dp/p >= 0. Limit is Vcap*(1+C*y), slack films expand
        # freely until this limit is reached. Stable root also at C=0.
        excess = max(0.0, free / cap - 1)
        y = (
            2
            * excess
            / (1 + compliance + sqrt((1 + compliance) ** 2 + 4 * compliance * excess))
        )
        vol = free / (1 + y)
        return State(
            room.p * y, vol, room.rho * vol, self.mass, air, max(0.0, cap - free)
        )

    def air_for_ballast(
        self, target, room=Room(), delta=0.0, cap=CELL_VOLUME, compliance=0.0
    ):
        """Mass of air to *reduce* support by target [kg] from uncompressed case.

        For a taut cell with compression y, ballast = rho*Vcap*y*(1+C*y).
        An already overfull cell can have a non-zero minimum compression.
        """
        check(target)
        unassisted = self.state(room, delta, 0, cap, compliance)
        if target < 0:
            raise ValueError("Target ballast must be nonnegative")
        v0 = self.volume(room, delta)
        if target + 1e-14 < room.rho * (v0 - unassisted.volume):
            raise ValueError("A vented ballonet cannot reduce existing compression")
        if target == 0:
            return 0.0
        r = target / (room.rho * cap)
        y = 2 * r / (1 + sqrt(1 + 4 * compliance * r))
        return max(0.0, room.rho * (cap * (1 + compliance * y) * (1 + y) - v0))

    def constrained(self, target, room=Room(), delta=0.0):
        """Required volume and pressure to reduce lift by target [kg].

        Returning V, isothermal gauge pressure, instantaneous ideal adiabatic
        gauge pressure, change in gas temperature for adiabatic compression.
        """
        check(target)
        v0 = self.volume(room, delta)
        v = v0 - target / room.rho
        if not 0 < v <= v0:
            raise ValueError("Impossible volume for pure compression")
        return (
            v,
            room.p * (v0 / v - 1),
            room.p * ((v0 / v) ** self.gamma - 1),
            (room.T + delta) * ((v0 / v) ** (self.gamma - 1) - 1),
        )
