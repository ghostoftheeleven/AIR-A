"""Оценки для AIR-A. Только физическая модель, без управления оборудованием.

Запуск: python3 research/flight_limits.py --help
В формулах используются СИ. Суффикс поля задаёт единицу при пересчёте.
"""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from math import (
    asinh, atan, cos, exp, expm1, fsum, hypot, isfinite, log, log10,
    log1p, pi, radians, sin, sqrt,
)

G = 9.80665
R = 8.314462618
AIR_M = 0.02896546
HE_M = 0.004002602


@dataclass(frozen=True)
class Sphere:
    diameter_cm: float = 60.0
    temp_c: float = 20.0
    pressure_kpa: float = 101.325
    film_g_m2: float = 27.6
    fittings_g: float = 5.0
    helium_fraction: float = 1.0  # mole fraction in a mixture with dry air
    volume_fraction: float = 1.0  # rest of the closed outer sphere contains air
    cd: float = 0.47
    added_mass_factor: float = 0.5

    def __post_init__(self):
        if not all(isfinite(x) for x in vars(self).values()):
            raise ValueError("Все параметры должны быть конечными числами")
        if self.temp_c <= -273.15 or min(self.diameter_cm, self.pressure_kpa, self.cd) <= 0:
            raise ValueError("Требуются положительные диаметр, абсолютная температура, давление и Cd")
        if min(self.film_g_m2, self.fittings_g, self.added_mass_factor) < 0:
            raise ValueError("Масса и присоединённая масса не могут быть отрицательными")
        if not (0 <= self.helium_fraction <= 1 and 0 < self.volume_fraction <= 1):
            raise ValueError("Некорректная объёмная доля")

    @property
    def rho(self):
        return (self.pressure_kpa * 1000) * AIR_M / (R * (273.15 + self.temp_c))

    @property
    def area(self):
        return pi * (self.diameter_cm / 200)**2

    @property
    def outer_volume(self):
        return pi * (self.diameter_cm / 100)**3 / 6

    @property
    def volume(self):
        return self.volume_fraction * self.outer_volume

    @property
    def lift_g(self):
        return 1000 * self.volume * self.rho * self.helium_fraction * (1 - HE_M / AIR_M)

    @property
    def envelope_g(self):
        # Additional internal partitions, if any, are part of the equipment mass.
        return self.film_g_m2 * 4 * self.area + self.fittings_g

    @property
    def equipment_limit_g(self):
        return self.lift_g - self.envelope_g

    @property
    def effective_kg(self):
        # At neutral buoyancy the entire mass equals the mass of displaced air.
        return (1 + self.added_mass_factor) * self.rho * self.outer_volume

    def excess_kg(self, equipment_g):
        """A positive lift margin is trimmed by ballast. Excess dry mass needs thrust."""
        return max(0, equipment_g - self.equipment_limit_g) * 0.001

    def cruise_force(self, equipment_g, airspeed):
        """Resultant steady force in N after adding any needed ballast."""
        return hypot(self.excess_kg(equipment_g) * G, self.drag(airspeed))

    @property
    def k(self):
        return 0.5 * self.rho * self.area * self.cd

    def drag(self, airspeed):
        return self.k * airspeed * abs(airspeed)

    def coast(self, speed, seconds, extra_kg=0):
        """Travel in still air without horizontal thrust. Return metres and speed in m/s."""
        if speed < 0 or seconds < 0 or extra_kg < 0:
            raise ValueError("Для движения по инерции нужны неотрицательные скорость, время и масса")
        length = (self.effective_kg + extra_kg) / self.k
        z = speed * seconds / length
        return length * log1p(z), speed / (1 + z)

    def glide_ratio(self, wing_area_m2=0.08, lift_coefficient=1):
        """Steady diagonal glide. Ignores all drag except that of the spherical hull."""
        if min(wing_area_m2, lift_coefficient) < 0:
            raise ValueError("Требуются неотрицательная площадь и коэффициент подъёмной силы")
        return wing_area_m2 * lift_coefficient / (self.cd * self.area)

    def stop(self, speed, reverse_n, extra_kg=0):
        """Constant horizontal reverse thrust, still air. Return metres, seconds."""
        if reverse_n <= 0 or speed < 0 or extra_kg < 0:
            raise ValueError("Для остановки нужна положительная обратная тяга и скорость ≥ 0")
        inertia = self.effective_kg + extra_kg
        metres = inertia * log1p(self.k * speed**2 / reverse_n) / (2 * self.k)
        seconds = inertia * atan(speed * sqrt(self.k / reverse_n)) / sqrt(self.k * reverse_n)
        return metres, seconds

    def reverse_force(self, speed, distance, extra_kg=0):
        if distance <= 0 or speed < 0 or extra_kg < 0:
            raise ValueError("Требуется положительный путь и неотрицательная скорость")
        x = 2 * self.k * distance / (self.effective_kg + extra_kg)
        return self.k * speed**2 * exp(-x) / -expm1(-x)

    def max_imbalance_g(self, metres, seconds):
        """Vertical drift from rest in still air. Constant Cd, no active thrust."""
        if metres < 0 or seconds <= 0:
            raise ValueError("Нужны неотрицательный путь и положительное время")
        x = self.k * metres / self.effective_kg
        # acosh(exp(x)), written for stability at large x.
        u = asinh(sqrt(expm1(2*x))) if x < 20 else x + log1p(sqrt(-expm1(-2 * x)))
        return 1000 * (self.effective_kg * u / seconds)**2 / (self.k * G)


def ideal_disk_w(thrust_n, area_m2, rho):
    """Unshrouded, ideal actuator disk at rest. No swirl or profile drag."""
    return thrust_n * sqrt(thrust_n / (2 * rho * area_m2))


def static_jet(thrust_n, area_cm2, rho):
    """Single uniform, pressure-matched free jet in still air. Speed, L/s, kinetic W."""
    if not (thrust_n >= 0 and area_cm2 > 0 and rho > 0):
        raise ValueError("Проверьте тягу, площадь и плотность")
    area = area_cm2 / 1e4
    speed = sqrt(thrust_n / (rho * area))
    return speed, 1000 * speed * area, 0.5 * thrust_n * speed


def fin_force_scale(rho, area_m2=0.08, length_m=0.2, amplitude_deg=40, frequency_hz=2):
    """Rectangular fins with sinusoidal angular motion. Multiply by UNKNOWN net coefficient."""
    peak_tip_speed = 2 * pi * frequency_hz * radians(amplitude_deg) * length_m
    return rho * area_m2 * peak_tip_speed**2 / 12


def paddle_thrust(airspeed, rho, frequency_hz=2.0, return_ratio=0.1, area_m2=0.08,
                  length_m=0.2, amplitude_deg=40, plate_cd=1.28, steps=720):
    """Illustrative quasi-steady drag model. Positive force points forward.

    The centreline of each rectangular fin swings around its edge. We project
    the normal force onto the direction of travel. During recovery the normal
    drag coefficient is reduced by the unknown factor return_ratio. Actual
    deformation, wake, rotation-induced lift, body interaction and sound are
    not resolved. A zero return_ratio describes perfect feathering.
    """
    if not (0 <= return_ratio <= 1 and frequency_hz > 0 and 0 < amplitude_deg < 90):
        raise ValueError("Проверьте параметры взмаха")
    if not (min(rho, area_m2, length_m, plate_cd) > 0 and steps >= 4):
        raise ValueError("Параметры расчёта плавников должны быть положительными")
    amplitude = radians(amplitude_deg)
    tip_max = 2*pi*frequency_hz*length_m*amplitude

    def at_phase(phi):
        projection = cos(amplitude * sin(phi))
        tip = tip_max * cos(phi)
        inflow = airspeed * projection
        # Integral of (tip*x-inflow) * abs(tip*x-inflow) across x=0..1.
        if abs(tip) < 1e-10:
            mean = -inflow * abs(inflow)
        else:
            mean = (abs(tip-inflow)**3 - abs(inflow)**3) / (3*tip)
        return projection * mean * (1 if tip > 0 else return_ratio)

    mean_axial = fsum(at_phase((i + 0.5)*2*pi/steps) for i in range(steps))/steps
    return 0.5 * rho * area_m2 * plate_cd * mean_axial


def acoustic_ceiling(background_dba, increase_db=1.0):
    """Isolated source level for incoherent addition. Not an audibility prediction."""
    if increase_db <= 0:
        raise ValueError("Допустимая прибавка должна быть положительной")
    return background_dba + 10 * log10(expm1(increase_db * log(10) / 10))


def main():
    p = ArgumentParser(description="Сравнение сферической оболочки AIR-A и тяги для движения")
    p.add_argument("--diameter-cm", type=float, default=60)
    p.add_argument("--equipment-g", type=float, default=70, help="всё, кроме газа, плёнки и швов с клапаном")
    p.add_argument("--helium", type=float, default=1, help="доля чистого гелия в смеси с воздухом (0…1)")
    p.add_argument("--fill", type=float, default=1, help="доля объёма ячейки (0…1], остальное занято воздухом")
    p.add_argument("--film", type=float, default=27.6, help="поверхностная плотность плёнки в г/м²")
    p.add_argument("--cd", type=float, default=0.47)
    p.add_argument("--temperature", type=float, default=20, help="°C")
    p.add_argument("--pressure", type=float, default=101.325, help="кПа")
    p.add_argument("--speed", type=float, default=0.3, help="скорость в неподвижном воздухе, м/с")
    p.add_argument("--brake-mn", type=float, default=30, help="горизонтальная обратная тяга, мН")
    p.add_argument("--delay", type=float, default=0.2, help="задержка до реверса, с")
    p.add_argument("--coast-s", type=float, default=5, help="движение по инерции без горизонтальной тяги, с")
    p.add_argument("--area-cm2", type=float, default=20, help="эффективное сечение статической струи, см²")
    p.add_argument("--background", type=float, default=25, help="выбранный фон, дБА")
    p.add_argument("--fins-hz", type=float, default=2, help="частота взмахов, Гц")
    p.add_argument("--return-ratio", type=float, default=0.1, help="доля сопротивления на возврате (0…1)")
    p.add_argument("--fins-m2", type=float, default=0.08, help="суммарная рабочая площадь плавников, м²")
    a = p.parse_args()
    if not all(isfinite(x) for x in vars(a).values()) or min(a.speed, a.equipment_g, a.delay) < 0:
        p.error("Проверьте параметры, массу и скорость")
    try:
        s = Sphere(diameter_cm=a.diameter_cm, temp_c=a.temperature, pressure_kpa=a.pressure,
                   film_g_m2=a.film, helium_fraction=a.helium, volume_fraction=a.fill, cd=a.cd)
        extra_kg = s.excess_kg(a.equipment_g)
        dist, duration = s.stop(a.speed, a.brake_mn / 1000, extra_kg)
        coast_dist, coast_end = s.coast(a.speed, a.coast_s, extra_kg)
        force = s.cruise_force(a.equipment_g, a.speed)
        jet, flow, power = static_jet(force, a.area_cm2, s.rho)
        fixed, moving = [paddle_thrust(u, s.rho, a.fins_hz, a.return_ratio, a.fins_m2)
                         for u in (0.0, a.speed)]
    except (ValueError, OverflowError) as err:
        p.error(str(err))
    print("  Ø см    Газ, л   Подъём, г   Оболочка, г   На всё остальное, г")
    for d in sorted({20, 25, 30, 40, 50, 55, 60, 65, 70, 80, 90, s.diameter_cm}):
        b = replace(s, diameter_cm=d)
        print(f"{d:6g} {b.volume*1000:9.2f} {b.lift_g:11.2f} {b.envelope_g:13.2f} {b.equipment_limit_g:20.2f}")
    delta = s.equipment_limit_g - a.equipment_g
    print(f"\nØ {s.diameter_cm:g} см. Воздух {s.rho:.5f} кг/м³. Масса оборудования {a.equipment_g:g} г.")
    if s.volume_fraction < 1:
        print("Внешний диаметр сохранён. Остаток объёма занят воздухом.")
    if s.equipment_limit_g < 0:
        print("Плавучести не хватает даже на оболочку. Следующие числа предполагают помощь тягой.")
    if delta >= 0:
        print(f"Для нейтрали нужно добавить {delta:.2f} г или уменьшить подъём.")
    else:
        print(f"Перегруз {-delta:.2f} г. Постоянная вертикальная тяга {-delta*G:.2f} мН.")
    mass = s.effective_kg + extra_kg
    print(f"Инерция с присоединённой массой соответствует {1000*mass:.1f} г.")
    print(f"Сопротивление при {a.speed:g} м/с ≈ {1000*s.drag(a.speed):.2f} мН. Полная тяга ≈ {1000*force:.2f} мН.")
    print(f"Статическая струя при этой тяге и {a.area_cm2:g} см² ≈ {jet:.2f} м/с, {flow:.2f} л/с, {1000*power:.1f} мВт в воздухе.")
    accel = mass * a.speed / 3 + s.drag(a.speed)
    print(f"Пик горизонтальной тяги для равноускоренного разгона за 3 с ≈ {1000*accel:.2f} мН.")
    if a.speed:
        print(f"Без горизонтальной тяги за {a.coast_s:g} с ≈ {coast_dist:.2f} м, скорость в конце {coast_end:.3f} м/с.")
        print(f"Уменьшение скорости вдвое за {mass/(s.k*a.speed):.2f} с на пути {mass*log(2)/s.k:.2f} м.")
    print(f"Идеализированное планирование для CL = 1 и площади 0,08 м² ≈ {s.glide_ratio():.2f} м на метр высоты.")
    print(f"Торможение при {a.brake_mn:g} мН ≈ {dist:.3f} м за {duration:.2f} с без задержки.")
    print(f"С учётом задержки {a.delay:g} с на прежней скорости путь ≈ {dist + a.delay*a.speed:.3f} м.")
    remaining = 0.5 - a.delay*a.speed
    if remaining > 0:
        brake = s.reverse_force(a.speed, remaining, extra_kg)
        print(f"Для полной остановки за 0,5 м при этой задержке нужно ≈ {1000*brake:.2f} мН обратной тяги.")
    else:
        print("За время задержки пройдены все 0,5 м или больше.")
    if delta >= 0:
        print(f"Допуск дисбаланса для дрейфа 10 см за 30 с ≈ {1000*s.max_imbalance_g(.1,30):.2f} мг.")
    print(f"Гипотеза для гребных плавников при {a.fins_hz:g} Гц, площадь {a.fins_m2:g} м² и доля возврата {a.return_ratio:g}.")
    print(f"Тяга вперёд на месте {1000*fixed:.2f} мН, на ходу {1000*moving:.2f} мН.")
    print(f"После вычета сопротивления корпуса по горизонтали {1000*(moving-s.drag(a.speed)):+.2f} мН.")
    print(f"При фоне {a.background:g} дБА и прибавке до 1 дБ вклад источника ≤ {acoustic_ceiling(a.background):.2f} дБА.")
    print("Это выбранная цель по шуму. Акустика из тяги не выводится.")


if __name__ == "__main__":
    main()
