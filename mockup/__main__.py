"""Local data workflow. See mockup/README.md for the measuring protocol."""

import json
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import report, tracking
from . import simulation as sim
from .pendulum import Rig


def demo(dest):
    if dest.exists():
        raise FileExistsError("Нужна новая папка для проверки")
    with TemporaryDirectory() as work:
        clip = Path(work) / "test.mkv"
        t, x, _ = sim.movie(clip)
        track = tracking.recover(tracking.scan(clip))
    data = report.analyze(
        dest,
        track.t,
        track.x_mm,
        sim.RIG,
        state="slot",
        track=track,
        synthetic=True,
        source="fixture",
    )
    error = track.x_mm - np.interp(track.t, t, x)
    checks = {
        "synthetic": True,
        "input_excess_g": sim.EXCESS,
        "recovered_excess_g": data["excess_g"],
        "true_b_s": sim.B,
        "true_k_m": sim.K,
        "rms_position_without_bias_mm": float(np.std(error)),
        "error_g": data["excess_g"] - sim.EXCESS,
    }
    report.save(dest / "verification.json", checks)
    if not data["usable"] or abs(checks["error_g"]) > 0.035 or np.std(error) > 0.35:
        raise ArithmeticError("Проверка синтетического движения не прошла")
    return checks


def main(args=None):
    cli = ArgumentParser(description="AIR-A · P1 · Анализ затухания")
    sub = cli.add_subparsers(dest="command", required=True)
    for k, title in (
        ("video", "Дорожка видео с метками"),
        ("csv", "Таблица времени и смещения"),
    ):
        cmd = sub.add_parser(k, help=title)
        cmd.add_argument("input", type=Path)
        cmd.add_argument("dest", type=Path)
        cmd.add_argument(
            "--length-mm", type=float, required=True, help="Рабочая длина одной нити"
        )
        cmd.add_argument(
            "--mass-g",
            type=float,
            required=True,
            help="Масса сборки с меткой, без нитей",
        )
        cmd.add_argument(
            "--cords-g",
            type=float,
            default=0.0,
            help="Сумма масс четырёх свободных нитей",
        )
        cmd.add_argument("--tare-excess-g", type=float, default=0.0)
        cmd.add_argument("--ratio", type=float, default=1.0)
        cmd.add_argument("--gravity", type=float, default=9.80665)
        cmd.add_argument("--state", choices=list(report.NAMES), default="control")
        cmd.add_argument("--block", type=int, default=1)
        cmd.add_argument("--start", type=float, default=0.0)
        cmd.add_argument("--stop", type=float)
        cmd.add_argument(
            "--quick",
            action="store_true",
            help="Пропустить два повторных расчёта с иной вертикальной инерцией",
        )
        cmd.add_argument(
            "--synthetic", action="store_true", help="Явно пометить проверочные данные"
        )
        if k == "video":
            cmd.add_argument(
                "--side-mm", type=float, default=36.0, help="Сторона чёрной рамки в мм"
            )
    sub.add_parser("demo", help="Проверка на искусственном видео").add_argument(
        "dest", type=Path
    )
    p = sub.add_parser("compare", help="Объединить завершённые блоки")
    p.add_argument("dest", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    a = cli.parse_args(args)
    try:
        if a.command == "compare":
            info = report.compare(a.dest, a.sources)
        elif a.command == "demo":
            info = demo(a.dest)
        else:
            rig = Rig(
                a.mass_g, a.length_mm, a.gravity, a.cords_g, a.tare_excess_g, a.ratio
            )
            track = None
            if a.command == "video":
                track = tracking.recover(
                    tracking.scan(a.input, a.start, a.stop), a.side_mm
                )
                t, x = track.t, track.x_mm
            else:
                t, x = report.read_csv(a.input, a.start, a.stop)
            info = report.analyze(
                a.dest,
                t,
                x,
                rig,
                a.state,
                a.block,
                track,
                a.synthetic,
                not a.quick,
                a.command,
            )
        print(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError, ArithmeticError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
