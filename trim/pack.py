"""H1 portable package, including data, Python sources and static simulator."""

import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

BASE = Path(__file__).resolve().parents[1]
TARGET = BASE / "output" / "AIR-A-H1-kit.zip"


def content():
    paths = [
        BASE / "research" / "flight_limits.py",
        BASE / "output" / "shell" / "mass.csv",
        BASE / "output" / "shell" / "projections.csv",
    ]
    for g in ("relief", "port"):
        paths.append(BASE / "output" / "bench" / "sheets" / g / "summary.csv")
    for path in (BASE / "trim", BASE / "output" / "bench" / "height"):
        paths.extend(
            p
            for p in sorted(path.rglob("*"))
            if p.is_file()
            and p.suffix
            in (".py", ".md", ".css", ".js", ".html", ".png", ".json", ".csv")
            and not any(x.startswith(".") for x in p.relative_to(path).parts)
        )
    files = {p.relative_to(BASE).as_posix(): p.read_bytes() for p in paths}
    files["README.md"] = (
        """# AIR-A · H1

[Симулятор высоты](output/bench/height/AIR-A-height.html) работает без подключения к сети.
[Исследование и исходные допущения](trim/README.md) · [Методика взвешивания](trim/WEIGHING.md).

Для пересчёта из этой папки нужны Python 3.10+, NumPy и SciPy. Для больших серий рекомендуется Numba. Сборка HTML использует Node.js. Все команды приведены в методике. Готовому симулятору Python и Node.js не требуются.

В комплекте только модель и пример лабораторного журнала на искусственных данных. Эксперимент на оборудовании не проводился. Код не подключается к двигателям.
"""
    ).encode()
    files["requirements.txt"] = (
        b"numpy>=1.24\nscipy>=1.10\n# Optional acceleration of trim.independent and trim.validation: numba\n"
    )
    files["SHA256SUMS"] = (
        "".join(f"{sha256(b).hexdigest()}  {p}\n" for p, b in sorted(files.items()))
    ).encode()
    return files


def main():
    files = content()
    with ZipFile(TARGET, "w", compression=ZIP_DEFLATED, compresslevel=9) as z:
        for path, data in files.items():
            z.writestr(path, data)
    with TemporaryDirectory() as tmp, ZipFile(TARGET) as z:
        assert z.testzip() is None
        z.extractall(tmp)
        for path, expected in files.items():
            actual = Path(tmp) / path
            assert actual.read_bytes() == expected
            if actual.suffix == ".md":
                for ref in re.findall(r"\]\(([^)]+)\)", actual.read_text()):
                    if not ref.startswith("https://"):
                        assert (actual.parent / ref).exists(), (path, ref)
    print(TARGET, len(files), TARGET.stat().st_size)


if __name__ == "__main__":
    main()
