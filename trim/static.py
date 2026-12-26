"""Make SI-based comparison tables. No device performance inferred."""

from dataclasses import asdict, replace
from math import pi

from research.flight_limits import G

from .gas import CELL_D, CELL_VOLUME, Charge, Room
from .pulses import ideal_cycle
from .trials import VENT_MZ, write
from .vertical import Body, HeightCase

ROOM = Room()
C = Charge.fill()
S = C.state()
# Constant *inlet* flow for thought experiment. Not a pressure-flow curve.
FLOW_L_MIN = 0.70


def weather():
    for name, r, dt in [
        ("reference", ROOM, 0.0),
        ("dry", replace(ROOM, rh=0.0), 0.0),
        ("humid_60", replace(ROOM, rh=0.6), 0.0),
        ("gas_0p01", ROOM, 0.01),
        ("gas_0p1", ROOM, 0.1),
        ("gas_1", ROOM, 1.0),
        ("warmer_1_same_xv", ROOM.weather(dt=1.0), 0.0),
        ("warmer_1_same_RH", replace(ROOM, t=21.0), 0.0),
        ("pressure_minus100", ROOM.weather(dp=-100.0), 0.0),
        ("pressure_plus100", ROOM.weather(dp=100.0), 0.0),
        ("pressure_minus1000", ROOM.weather(dp=-1000.0), 0.0),
    ]:
        s = C.state(r, dt)
        fixed = Charge.fill(r).state(r)
        # Compare (a) sealed with slack, (b) sealed in a perfectly rigid
        # pressure-capable vessel at the reference gas volume, (c) refilled.
        yield {
            "case": name,
            "T_C": r.t,
            "gas_delta_K": dt,
            "RH": r.rh,
            "water_fraction": r.xv,
            "p_Pa": r.p,
            "z": r.z,
            "rho_air": r.rho,
            "sealed_volume_L": 1000 * s.volume,
            "gas_g": 1000 * s.gas,
            "slack_L": 1000 * s.headroom,
            "support_g": 1000 * s.lift,
            "change_mg": 1e6 * (s.lift - S.lift),
            "rigid_change_mg": 1e6 * (r.rho - ROOM.rho) * S.volume,
            "refill_change_mg": 1e6 * (fixed.lift - S.lift),
        }


def ballast():
    for g in (0.01, 0.03, 0.10, 0.25, 0.5):
        for cap in (CELL_VOLUME, C.volume()):
            for k in (0.0, 1.0, 3.0, 10.0, 30.0):
                air = C.air_for_ballast(g * 0.001, cap=cap, compliance=k)
                s = C.state(air=air, cap=cap, compliance=k)
                extra = (air / ROOM.rho - (cap - C.volume())) * 1000
                yield {
                    "target_g": g,
                    "limit_L": cap * 1000,
                    "compliance": k,
                    "initial_space_L": (cap - C.volume()) * 1000,
                    "air_g": air * 1e3,
                    "increment_mL": 1e3 * extra,
                    "gauge_Pa": s.gauge,
                    "final_L": 1000 * s.volume,
                    "expansion_mL": (s.volume - cap) * 1e6,
                    "increment_at_0p7_s": 60 * extra / FLOW_L_MIN,
                    "from_empty_at_0p7_s": 60e3 * air / ROOM.rho / FLOW_L_MIN,
                    "net_change_g": (S.lift - s.lift) * 1e3,
                }


def thermal():
    head = (ROOM.rho - C.mass / S.volume) * G * (6 * S.volume / pi) ** (1 / 3)
    for g in (0.007, 0.01, 0.03, 0.1, 0.25, 0.5, 1.0):
        v, p_iso, p_ad, d_ad = C.constrained(g * 0.001)
        d = g * 0.001 * ROOM.T / S.displaced
        yield {
            "target_g": g,
            "volume_change_mL": 1e6 * (S.volume - v),
            "helium_isotherm_Pa": p_iso,
            "helium_adiabatic_Pa": p_ad,
            "adiabatic_warming_K": d_ad,
            "equator_load_N": p_iso * pi * (6 * v / pi) ** (2 / 3) / 4,
            "radius_change_mm": (
                (6 * S.volume / pi) ** (1 / 3) - (6 * v / pi) ** (1 / 3)
            )
            * 500,
            "rigid_air_tank_1L_Pa": ROOM.p * g / ROOM.rho,
            "warming_for_extra_lift_K": d,
            "heating_J": d * C.cp,
            "holding_power_tau120_W": d * C.cp / 120,
            "hydrostatic_span_Pa": head,
        }


def dwell():
    for name, m in [("idle", Body().mz), ("vent16", VENT_MZ)]:
        for cd in [0.5, 0.8, 1.2]:
            b = Body(mz=m, cd=cd)
            for t in (5, 10, 20, 30, 45, 60, 90, 120, 300):
                tol = b.tolerance(t)
                yield {
                    "case": name,
                    "mass_kg": m,
                    "cd": cd,
                    "sec": t,
                    "distance_cm": 10.0,
                    "max_imbalance_mg": 1e6 * tol,
                    "max_draft_mm_s": 1000 * b.max_draft(t),
                    "max_dT_mK": 1e3 * tol * ROOM.T / S.displaced,
                    "max_delta_pressure_Pa": tol * ROOM.p / (S.displaced - tol),
                    "force_mN": tol * G * 1000,
                }


def natural():
    examples = (
        [("heat", {"power": p}) for p in (0.1, 0.5, 1.0)]
        + [("lift", {"excess": g * 0.001}) for g in (0.007, 0.01, 0.1, 0.5)]
        + [("wind", {"draft": v}) for v in (0.01, 0.03, 0.05, 0.1)]
        + [("loss", {"leak": r / (86400 * 1e3)}) for r in (0.077, 0.35, 1.0)]
    )
    for key, kw in examples:
        for tau in [35.0, 120.0, 240.0]:
            for gradient in (0.0, 0.5, 1.0):
                c = HeightCase(tau=tau, gradient=gradient, **kw)
                sol = c.run(sec=300.0, stop=0.1, max_step=1.5)
                z, v, d = sol.y[:, -1]
                yield {
                    "type": key,
                    "tau_s": tau,
                    "gradient_K_m": gradient,
                    "gas_power_W": c.power,
                    "vertical_draft_m_s": c.draft,
                    "excess_g": c.excess * 1e3,
                    "loss_g_day": c.leak * 86400 * 1e3,
                    "crossed": int(sol.status == 1),
                    "time_s": sol.t[-1],
                    "end_z_m": z,
                    "end_v_m_s": v,
                    "end_delta_K": d,
                    "max_abs_m": max(abs(sol.y[0])),
                }


def dimensions():
    for vol in (S.volume, S.headroom, CELL_VOLUME):
        dia = (6 * vol / pi) ** (1 / 3)
        yield {
            "liters": vol * 1000,
            "diam_mm": dia * 1000,
            "area_m2": pi * dia**2,
            "film18_g": 18 * pi * dia**2,
            "film27p6_g": 27.6 * pi * dia**2,
            "diameter_ratio": dia / CELL_D,
        }


def cycles():
    for g in [0.01, 0.03, 0.1, 0.25, 0.5, 1.0, 2.0]:
        for force in [5, 10, 15, 20, 30, 45, 60]:
            if g * G < force:
                yield dict(
                    excess_g=g,
                    force_mN=force,
                    limit_cm=8.0,
                    **asdict(ideal_cycle(g * 0.001, force * 0.001)),
                )


if __name__ == "__main__":
    for fn in (weather, ballast, thermal, dwell, natural, dimensions, cycles):
        write(fn.__name__, fn())
