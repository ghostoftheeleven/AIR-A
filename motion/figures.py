"""Static, reproducible figures for the M1 technical notes. No lab readings."""

import csv
import json
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from . import stepresponse as sr
from .authority import facets, profile_max
from .room import Move
from .wrench import Split

INK = "#172e3b"
SUB = "#4a6370"
TEAL = "#00776a"
BLUE = "#31598e"
AMBER = "#ad5519"
GRAY = "#a9b8bd"
PAPER = "#ffffff"
GRID = "#d9e3e3"
ROOT = Path("output/bench/motion")


def canvas(title, note, foot, shape=(11.2, 5.1)):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "axes.labelcolor": SUB,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
        }
    )
    fig = plt.figure(figsize=shape, dpi=130, facecolor=PAPER)
    fig.text(0.046, 0.91, title, fontsize=17, fontweight="bold", ha="left")
    fig.text(0.046, 0.849, note, fontsize=10.6, color=SUB)
    fig.text(0.046, 0.035, foot, fontsize=9.6, color=SUB)
    return fig


def save(fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=152, metadata={"Software": "AIR-A  M1"})
    plt.close(fig)


def comma(x, n=1):
    return f"{x:.{n}f}".replace(".", ",")


def minimum(m, limits):
    f = facets(Split(m.tilt, m.fraction))
    z = abs(f[:, 2]) * m.hold
    a, b = (f @ m.basis()).T
    u = 1.0 / (1.0 - m.ramp)
    terms = profile_max(b * u * u, a * u / m.ramp)
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = limits[:, None] * 0.001 - z
        return np.sqrt(np.where(cap <= 0, np.inf, terms / cap).max(axis=1))


def travel(folder):
    fig = canvas(
        "Сколько времени займёт манёвр при заданной тяге",
        "Предел одного сектора в мН. Разгон и торможение по 25% времени, четыре сектора без реверса.",
        "Бежевая полоса относится к запасу ±30 мН. Точки показывают время при 150 мН на сектор.",
        (11.4, 5.4),
    )
    cap = np.linspace(0, 320, 801)
    for k, m in enumerate([Move(kind="shift"), Move(), Move(arc=360)]):
        ax = fig.add_axes([0.063 + 0.323 * k, 0.243, 0.258, 0.49])
        ax.set_title(
            ("Сдвиг на 60 см", "Дуга 90°", "Полный круг")[k], loc="left", pad=12
        )
        top = [12, 24, 80][k]
        ax.set(
            xlim=(0, 320),
            ylim=(0, top),
            xticks=[0, 80, 160, 240, 320],
            yticks=np.linspace(0, top, 5),
        )
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, v: f"{x:g} с"))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.axvspan(0, m.effort()["hover_mN"], color="#f8eadd", zorder=-1)
        for z, colour, ls in ((0.030, TEAL, "-"), (0.003, BLUE, "--")):
            vals = minimum(replace(m, hold=z), cap)
            ax.plot(
                cap,
                vals,
                color=colour,
                lw=2.3,
                ls=ls,
                label="По высоте ±" + str(round(z * 1000)) + " мН",
            )
            if z == 0.03:
                y = minimum(m, np.array([150.0]))[0]
                ax.scatter([150], [y], c=colour, s=24, zorder=3)
                ax.annotate(
                    comma(y) + " с",
                    (150, y),
                    xytext=(8, 8),
                    textcoords="offset points",
                    color=TEAL,
                    fontweight="bold",
                )
        if k == 1:
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.145),
                frameon=False,
                ncol=2,
                fontsize=10,
            )
    save(fig, folder, "time")


def scenario(folder):
    fig = canvas(
        "Расписание реверса зависит от свойств аппарата",
        "Требуемый предел сектора для круга радиусом 1,2 м. При реверсе сектор отключается на 0,2 с.",
        "Слева направо набор сценариев расширяется. Усилия остальных секторов подбираются отдельно для каждой ситуации.",
        (11.4, 5.6),
    )
    for j, duration in enumerate([12, 30]):
        ax = fig.add_axes([0.068 + j * 0.49, 0.235, 0.40, 0.48])
        ax.set_title(f"Круг за {duration} с  ·  мН", loc="left", pad=16)
        with (folder.parent / "design" / f"robust_{duration}.csv").open(
            encoding="utf-8"
        ) as f:
            records = [r for r in csv.DictReader(f) if float(r["dead_s"]) == 0.2]
        x = np.arange(4)
        top = (960, 200)[j]
        ax.set_axisbelow(True)
        ax.set(ylim=(0, top), yticks=np.arange(0, top + 1, 200 if not j else 40))
        ax.grid(axis="y", lw=0.7, color=GRID)
        for k, (key, col, label) in enumerate(
            [
                ("max_replan_200ms_mN", TEAL, "Индивидуальное расписание"),
                ("common_peak_mN", AMBER, "Общее расписание"),
                ("no_reverse_mN", GRAY, "Без реверса"),
            ]
        ):
            data = [float(r[key]) for r in records]
            b = ax.bar(x + (k - 1) * 0.25, data, width=0.227, color=col, label=label)
            ax.bar_label(
                b, labels=[f"{v:.0f}" for v in data], padding=3, fontsize=8, color=INK
            )
        ax.set_xticks(x, ("Исходный", "Углы", "Тяга", "Нагрузка"))
        ax.tick_params(axis="x", labelsize=9.5)
        if j == 0:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="lower center",
                bbox_to_anchor=(0.5, 0.070),
                ncol=3,
                frameon=False,
            )
    save(fig, folder, "cases")


def response(folder):
    fig = canvas(
        "Как измерить задержку при смене направления",
        "Искусственная запись для проверки обработки. Трёхкомпонентная сила после вычета нуля и поворота осей.",
        "Сетка 2 мс. Принятый критерий проверяет также момент и направление вращения до конца контрольного интервала.",
        (11.4, 5.3),
    )
    src = folder.parent / "response"
    cfg = sr.load(src / "synthetic-fixture.json")
    t, _r, f, _m, p = sr.read(src / "synthetic-fixture.csv", cfg)
    F, _ = sr.compensate(f, p, cfg.transform)
    out = json.loads((src / "synthetic-result.json").read_text())
    target = np.asarray(out["second"]["F_mN"])
    ts = 1000 * (t - cfg.command_s)
    event = 1000 * out["time_to_band_s"]
    left = fig.add_axes([0.075, 0.20, 0.43, 0.54])
    right = fig.add_axes([0.575, 0.20, 0.38, 0.54])
    for ax in (left, right):
        ax.set(
            xlim=(-50, 350), xlabel="Время от команды, мс", xticks=[0, 100, 200, 300]
        )
        ax.axvspan(0, event, color="#faecdd")
        ax.axvline(0, color=SUB, lw=1)
        ax.axvline(event, color=AMBER, lw=1.2, ls="--")
        ax.grid(axis="y", lw=0.7, color=GRID)
    left.set_title("Реакция сектора, мН", loc="left", pad=12)
    for i, c in enumerate([BLUE, TEAL, AMBER]):
        left.plot(ts, F[:, i], color=c, label=("X", "Y", "Z")[i], lw=2)
    left.set_ylim(-95, 72)
    left.legend(ncol=3, loc="lower right", frameon=False)
    right.set_title("Отклонение от конечного вектора, мН", loc="left", pad=12)
    error = sr.norm(F - target)
    right.plot(ts, error, color=INK, lw=2)
    right.set_ylim(-5, 185)
    right.text(event + 15, 138, comma(event, 0) + " мс", color=AMBER, fontweight="bold")
    right.text(event + 15, 115, "вход в допуск", color=AMBER)
    right.axhline(0.1 * sr.norm(target), color=TEAL, ls="--", lw=1.3)
    right.text(215, 17, "10% силы", color=TEAL)
    save(fig, folder, "response")


def main(path=ROOT):
    target = path / "plots"
    target.mkdir(exist_ok=True, parents=True)
    for routine in (travel, scenario, response):
        routine(target)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    main(cli.parse_args().root)
