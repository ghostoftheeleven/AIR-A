"""Portable M1 release with synthetic tests, tables and a static planner."""

import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "output"
B = OUT / "bench"
TARGET = OUT / "AIR-A-M1-kit.zip"
FILES = {
    "research": "flight_limits maneuvers arc_planner forward propulsion study shell shell_flow",
    "prototype": "louver cfd read_flow series geometry layout allocator",
}


def collect():
    sources = []
    for parent, stems in FILES.items():
        sources.extend(BASE / parent / (s + ".py") for s in stems.split())
    for directory in (BASE / "motion", B / "inertia", B / "sheets", B / "motion"):
        sources.extend(
            p
            for p in directory.rglob("*")
            if p.is_file()
            and p.suffix
            in (
                ".py",
                ".cpp",
                ".md",
                ".css",
                ".html",
                ".js",
                ".png",
                ".csv",
                ".npz",
                ".json",
            )
            and not any(q.startswith(".") for q in p.relative_to(directory).parts)
        )
    sources.extend(
        [
            B / "array/base/summary.csv",
            B / "span/controls/summary.csv",
            B / "span/screen/summary.csv",
        ]
    )
    sources.extend((B / "span/screen").glob("*_span.csv"))
    files = {p.relative_to(BASE).as_posix(): p.read_bytes() for p in sorted(sources)}
    if "motion/README.md" not in files:
        raise FileNotFoundError("M1 source")
    files["motion/README.md"] = (
        files["motion/README.md"]
        .decode()
        .replace(" · [Скачать комплект M1](../output/AIR-A-M1-kit.zip)", "")
        .encode()
    )
    files["README.md"] = """# AIR-A · M1

[Открыть планировщик манёвров в браузере](output/bench/motion/room/AIR-A-room.html)

[Как читать результаты и повторить расчёты](motion/README.md) · [Инерция и воздух](motion/AIR.md) · [Управление](motion/CONTROL.md) · [Калибровка](motion/RESPONSE.md) · [Разделение каналов](motion/STRIPS.md)

Распакуйте архив целиком. Сеть и установка программ для просмотра не требуются. Код рассчитан на Linux с Python, NumPy, SciPy и компилятором g++. Проверка второй реализации использует Node.js. Для рисунков требуется Matplotlib.

В комплект входят расчёты и искусственные записи. Физических испытаний нет. Имитационная модель работает локально и не соединяется с двигателями. Включены только сводные таблицы гидродинамики, используемые при анализе полос, без полных полей OpenFOAM.
""".encode()
    files["requirements.txt"] = b"numpy>=1.26\nscipy>=1.11\nmatplotlib>=3.8\n"
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    return files


def pack():
    files = collect()
    TARGET.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=TARGET.parent) as tmp:
        tmp = Path(tmp)
        stage = tmp / TARGET.name
        with ZipFile(stage, "w", compression=ZIP_DEFLATED, compresslevel=8) as z:
            for name, data in sorted(files.items()):
                z.writestr(name, data)
        with ZipFile(stage) as z:
            if z.testzip() is not None:
                raise ArithmeticError("ZIP check failed")
            z.extractall(tmp)
        for name, data in files.items():
            f = tmp / name
            if data != f.read_bytes():
                raise ArithmeticError(name)
            if f.suffix == ".md":
                for ref in re.findall(r"\]\(([^)]+)\)", data.decode()):
                    if ref.startswith("https://"):
                        continue
                    target = (f.parent / ref.partition("#")[0]).resolve()
                    if not target.is_file() or tmp.resolve() not in target.parents:
                        raise FileNotFoundError((name, ref))
        stage.replace(TARGET)
    print(TARGET, len(files), TARGET.stat().st_size)


if __name__ == "__main__":
    pack()
