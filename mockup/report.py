"""Audit one free-decay record or a blocked, paired set of records."""

import csv
import hashlib
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from .pendulum import fit

STATES = ("shell", "slot", "vent")
NAMES = {
    "shell": "Закрытый корпус",
    "slot": "Щели",
    "vent": "Щели и окна",
    "control": "Контроль",
}
ALPHA = 0.05


def read_csv(path, start=0.0, stop=None):
    if (
        not np.isfinite(start)
        or start < 0
        or (stop is not None and (not np.isfinite(stop) or stop <= start))
    ):
        raise ValueError("Проверьте границы фрагмента")
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        items = csv.DictReader(src)
        if not {"t_s", "x_mm"} <= set(items.fieldnames or ()):
            raise ValueError("Нужен CSV с заголовком t_s,x_mm")
        points = np.array([[float(r["t_s"]), float(r["x_mm"])] for r in items])
    if (
        not points.size
        or not np.isfinite(points).all()
        or np.any(np.diff(points[:, 0]) <= 0)
    ):
        raise ValueError("Проверьте исходные данные и порядок времени")
    t = points[:, 0] - points[0, 0]
    keep = (t >= start) & (t <= stop if stop is not None else True)
    return t[keep], points[keep, 1]


def table(path, rows):
    rows = list(rows)
    with path.open("x", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save(path, data):
    with path.open("x", encoding="utf-8") as dst:
        json.dump(data, dst, ensure_ascii=False, indent=2, allow_nan=False)
        dst.write("\n")


def sensitivity(result, refit=True):
    """One variable at a time. Values are examples, not instrument accuracy."""
    rig = result.rig
    z = result.point[2]
    base = result.excess_g
    rows = []
    for field, amount in [
        ("length_mm", 1.0),
        ("mass_g", 0.1),
        ("cords_g", 0.03),
        ("gravity", 0.03),
        ("time_fraction", 0.001),
        ("tare_excess_g", 0.1),
    ]:
        for sign in (-1, 1):
            delta = sign * amount
            if field == "time_fraction":
                value = rig.inferred(z / (1.0 + delta))
            else:
                changed = getattr(rig, field) + delta
                if field == "cords_g" and changed < 0:
                    continue
                if field in ("gravity", "length_mm", "mass_g") and changed <= 0:
                    continue
                trial = replace(rig, **{field: changed})
                value = trial.inferred(z)
            rows.append(
                {
                    "input": field,
                    "shift": delta,
                    "excess_g": value,
                    "change_g": value - base,
                    "method": "scale",
                }
            )
    if refit:
        for sign in (-1, 1):
            ratio = rig.ratio * (1.0 + 0.2 * sign)
            if not 0.15 <= ratio <= 8.0:
                continue
            varied = fit(
                result.t,
                result.x * 1000.0,
                replace(rig, ratio=ratio),
                guess=result.point,
            )
            rows.append(
                {
                    "input": "ratio",
                    "shift": ratio - rig.ratio,
                    "excess_g": varied.excess_g,
                    "change_g": varied.excess_g - base,
                    "method": "refit",
                }
            )
    return rows


def chart(dest, record, data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rc_context
    from matplotlib.ticker import MaxNLocator

    with rc_context(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#b3c5ca",
            "xtick.color": "#466574",
            "ytick.color": "#466574",
        }
    ):
        fig, (top, bot) = plt.subplots(
            2, 1, figsize=(11.2, 6.45), height_ratios=[2.5, 1.0], sharex=True
        )
        fig.subplots_adjust(left=0.095, right=0.96, top=0.75, bottom=0.132, hspace=0.33)
        header = "Синтетическая проверка" if data["synthetic"] else NAMES[data["state"]]
        fig.text(
            0.087,
            0.927,
            "AIR-A   /   P1       " + header.upper(),
            color="#087984",
            fontsize=10,
            weight="bold",
        )
        fig.text(
            0.087,
            0.838,
            "Свободное движение на подвесе",
            fontsize=19,
            weight="bold",
            color="#193047",
        )
        fig.text(
            0.956,
            0.922,
            f"Период без потерь     {record.period_s:.4f} с",
            color="#2a4858",
            ha="right",
            fontsize=11,
        )
        fig.text(
            0.956,
            0.852,
            f"Инерция сверх показания весов     {record.excess_g:+.3f} г",
            color="#2a4858",
            ha="right",
            fontsize=11,
        )
        t = record.t
        center = record.point[5]
        top.scatter(
            t,
            (record.x - center) * 1.0e3,
            s=7,
            alpha=0.72,
            color="#ef922b",
            linewidth=0,
            label="Отсчёты",
        )
        top.plot(
            t, (record.calc - center) * 1.0e3, color="#00757e", lw=1.48, label="Модель"
        )
        top.set_ylabel("Смещение, мм", labelpad=9)
        top.legend(loc="upper right", framealpha=0.97, ncol=2, fontsize=9)
        bot.axhline(0, color="#94aab1", lw=0.9)
        bot.plot(t, record.residual, color="#305877", lw=0.8)
        bot.set_xlabel("Время от начала фрагмента, с", labelpad=7)
        bot.set_ylabel("Невязка, мм", labelpad=9)
        bot.yaxis.set_major_locator(MaxNLocator(4))
        for ax in (top, bot):
            ax.set_axisbelow(True)
            ax.grid(True, color="#dfe7ea", lw=0.63)
            ax.set_xlim(t[0], t[-1])
        fig.savefig(dest, dpi=155)
        plt.close(fig)


def analyze(
    dest,
    t,
    x,
    rig,
    state="control",
    block=1,
    track=None,
    synthetic=False,
    refit=True,
    source="csv",
):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError("Укажите новую папку результатов")
    if state not in NAMES or block < 1:
        raise ValueError("Проверьте режим и номер блока")
    record = fit(t, x, rig)
    raw = np.column_stack((record.t, record.x))
    # Rounded times reject copies of the same captured trajectory with a clock offset.
    digest = hashlib.sha256(
        np.round(raw - raw[0], decimals=9).astype("<f8").tobytes()
    ).hexdigest()
    data = {
        **record.row(),
        "synthetic": bool(synthetic),
        "state": state,
        "block": int(block),
        "record": digest,
        "source": source,
    }
    if track is not None:
        data["tracking"] = track.geometry(record)
        data["flags"].extend(data["tracking"]["flags"])
    data["usable"] = not data["flags"]
    scale = sensitivity(record, refit)
    dest.mkdir(parents=True, exist_ok=False)
    if track is not None:
        table(dest / "track.csv", track.rows())
    table(
        dest / "fit.csv",
        (
            {"t_s": t, "x_mm": x * 1000.0, "model_mm": y * 1000.0, "error_mm": e}
            for t, x, y, e in zip(record.t, record.x, record.calc, record.residual)
        ),
    )
    table(dest / "sensitivity.csv", scale)
    save(dest / "result.json", data)
    chart(dest / "fit.png", record, data)
    label = "Синтетическая проверка" if synthetic else NAMES[state]
    notes = [
        "# P1 · " + label,
        "",
        f"Отсчётов {len(record.t)}, полных периодов около {record.cycles:.1f}.",
        "",
        f"Период без потерь по модели {record.period_s:.5f} с. "
        + f"Эффективная горизонтальная инерция {data['horizontal_inertia_g']:.3f} г. "
        + f"После вычета показания весов и поправки на оснастку остаётся {record.excess_g:+.3f} г.",
        "",
        f"Среднеквадратичная невязка {record.rms_mm:.3f} мм.",
        "",
        "![Измеренная и расчётная траектории](fit.png)",
        "",
        "В sensitivity.csv входные величины изменены по очереди. Это примеры чувствительности. Доверительный интервал по одному запуску не оценивался.",
    ]
    if data["flags"]:
        notes.extend(
            ["", "Сигналы для перепроверки", "", *["- " + s for s in data["flags"]]]
        )
    if synthetic:
        notes.extend(
            [
                "",
                "Параметры движения заданы программно. Все числа на этой странице относятся к тесту алгоритма.",
            ]
        )
    (dest / "README.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    return data


def paired(rows):
    """Two preselected contrasts. Conservative two-sided t intervals by Bonferroni."""
    pairs = {}
    seen = set()
    synthetic = set()
    for data in rows:
        mode = data["state"]
        if not data["usable"] or data["flags"]:
            raise ValueError("Повторите забракованную запись")
        if data["record"] in seen:
            raise ValueError("Повторно использована одна траектория")
        seen.add(data["record"])
        synthetic.add(data["synthetic"])
        if mode not in STATES:
            raise ValueError("Не указан один из трёх режимов")
        block = int(data["block"])
        if block < 1:
            raise ValueError("Номер блока меньше единицы")
        entry = pairs.setdefault(block, {})
        if mode in entry:
            raise ValueError("Две записи для одного режима и блока")
        entry[mode] = data
    if len(synthetic) != 1:
        raise ValueError("Отдельно обработайте синтетику и эксперимент")
    n = len(pairs)
    if n < 5 or any(set(q) != set(STATES) for q in pairs.values()):
        raise ValueError("Нужно минимум пять полных блоков по три режима")
    for k in ("gravity", "cords_g", "tare_excess_g"):
        if np.ptp([r[k] for r in rows]) > 1.0e-6:
            raise ValueError(f"В объединяемой серии различается {k}")
    threshold = float(student.ppf(1 - ALPHA / 4, n - 1))
    out = []
    for a, b in itertools.pairwise(STATES):
        diff = np.array(
            [
                float(q[b]["excess_g"] - q[a]["excess_g"])
                for _, q in sorted(pairs.items())
            ]
        )
        if not np.all(np.isfinite(diff)):
            raise ValueError("Проверьте инерцию")
        avg = float(diff.mean())
        width = threshold * float(np.std(diff, ddof=1)) / np.sqrt(n)
        out.append(
            {
                "first": a,
                "second": b,
                "blocks": n,
                "mean_change_g": avg,
                "median_change_g": float(np.median(diff)),
                "lower_g": avg - width,
                "upper_g": avg + width,
                "changes_g": diff.tolist(),
            }
        )
    return {
        "blocks": n,
        "synthetic": synthetic.pop(),
        "coverage_family": 0.95,
        "method": "paired t, two two-sided contrasts, Bonferroni",
        "comparisons": out,
    }


def compare(dest, paths):
    records = [
        json.loads((Path(p) / "result.json").read_text(encoding="utf8")) for p in paths
    ]
    data = paired(records)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "comparisons.json", data)
    label = "Синтетические данные" if data["synthetic"] else "Сравнение испытаний"
    report = [
        "# P1 · " + label,
        "",
        f"Полных блоков {data['blocks']}. Отрицательная разность соответствует снижению инерции.",
        "",
        "| Изменение | Средняя разность, г | Границы, г |",
        "|---|---:|---:|",
    ]
    for row in data["comparisons"]:
        report.append(
            f"| {NAMES[row['first']]} → {NAMES[row['second']]} | {row['mean_change_g']:+.3f} | "
            + f"{row['lower_g']:+.3f} … {row['upper_g']:+.3f} |"
        )
    report.extend(
        [
            "",
            "Парные интервалы Стьюдента для двух заданных сравнений, с поправкой Бонферрони. "
            + "Семейный уровень 95% при независимых блоках и нормальности парных разностей. "
            + "Учтена повторяемость. Ошибки длины, времени, массы и адекватность модели проверяйте отдельно.",
        ]
    )
    (dest / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return data
