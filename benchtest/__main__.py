"""Run from the root of AIR-A with python3 -m benchtest --help."""

import json
from argparse import ArgumentParser
from pathlib import Path

from . import listening, sound, trials


def main(args=None):
    cli = ArgumentParser(description="AIR-A · Обработка записей неподвижного стенда")
    commands = cli.add_subparsers(dest="command", required=True)
    b = commands.add_parser("budget", help="Бюджет звука у слушателя")
    m = commands.add_parser("plan", help="Создать пустые бланки в новой папке")
    for p in (b, m):
        p.add_argument("--room", type=float, default=25.0, help="Фоновый уровень в дБА")
        p.add_argument(
            "--limit", type=float, default=1.0, help="Допустимая прибавка в дБ"
        )
        p.add_argument(
            "--channels",
            type=int,
            default=4,
            help="Число равных независимых источников",
        )
        p.add_argument("--other", type=float, help="Сумма остальных источников в дБА")
    m.add_argument("folder", type=Path)
    m.add_argument("--mode", choices=("sector", "whole"), default="sector")
    m.add_argument("--variants", nargs=2, default=("Q848", "S848"))
    m.add_argument(
        "--target", type=float, default=10.0, help="Положительная проекция силы в мН"
    )
    m.add_argument("--blocks", type=int, default=3, help="По четыре испытания в блоке")
    m.add_argument(
        "--seed", type=int, help="Фиксировать порядок вариантов для повторения"
    )
    r = commands.add_parser("report", help="Проверить полную серию и выпустить отчёт")
    r.add_argument("path", type=Path)
    r.add_argument("dest", type=Path)
    l = commands.add_parser(
        "listen-plan", help="Раздельные бланки для оператора и слушателя"
    )
    l.add_argument("folder", type=Path)
    l.add_argument("--trials", type=int, default=40, dest="n")
    s = commands.add_parser("listen-score", help="Оценить одну завершённую серию")
    s.add_argument("folder", type=Path)
    d = commands.add_parser(
        "listen-design", help="Возможные исходы до начала прослушивания"
    )
    d.add_argument("--trials", type=int, default=40, dest="n")
    obj = vars(cli.parse_args(args))
    cmd = obj.pop("command")
    func = {
        "budget": sound.budget,
        "plan": trials.create,
        "report": trials.report,
        "listen-plan": listening.create,
        "listen-score": listening.score,
        "listen-design": listening.design,
    }[cmd]
    try:
        out = func(**obj)
        print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
