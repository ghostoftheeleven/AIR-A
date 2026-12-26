"""Build a self-contained workshop and measurement archive. No raw videos."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def build(base):
    base = Path(base)
    book = base / "output/pdf/AIR-A-P1-workshop.pdf"
    run = base / "output/bench/P1"
    files = [
        book,
        *[
            p
            for p in run.rglob("*")
            if p.is_file() and p.suffix in (".glb", ".png", ".csv", ".json", ".md")
        ],
    ]
    files.extend(
        f for f in (base / "mockup").iterdir() if f.suffix in (".py", ".txt", ".md")
    )
    for folder, names in [
        (
            "prototype",
            "__init__ layout louver geometry paper exclusive cfd series read_flow steering",
        ),
        ("motion", "__init__ added sheets apertures"),
        (
            "research",
            "shell flight_limits study propulsion maneuvers forward arc_planner",
        ),
    ]:
        files.extend(base / folder / (n + ".py") for n in names.split())
    files.append(base / "motion/panels.cpp")
    data = {f.relative_to(base).as_posix(): f.read_bytes() for f in sorted(files)}
    data["research/__init__.py"] = b'"""AIR-A reference geometry."""\n'
    data["START.md"] = (
        "# AIR-A · Бумажный Призрак P1\n\n"
        "Откройте [книгу](output/pdf/AIR-A-P1-workshop.pdf). Для печати нужны листы 5–18 в масштабе 100% на A4. "
        "Сначала проверьте контрольные размеры.\n\n"
        "В [памятке](mockup/README.md) описаны съёмка и локальная обработка. "
        "В [папке с видами](output/bench/P1/views/) лежат 3D-модели GLB и иллюстрации.\n\n"
        "Натурные испытания ещё не проводились. Папка demo содержит искусственные данные."
        "\n"
    ).encode()
    data["SHA256SUMS"] = "".join(
        hashlib.sha256(v).hexdigest() + "  " + k + "\n" for k, v in data.items()
    ).encode()
    name = base / "output/AIR-A-P1-kit.zip"
    with ZipFile(name, "w") as archive:
        for k, v in data.items():
            entry = ZipInfo(k)
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, v)
    with ZipFile(name) as archive:
        if archive.testzip() is not None or any(
            archive.read(k) != v for k, v in data.items()
        ):
            raise OSError("Archive verification failed")
    return name


if __name__ == "__main__":
    print(build(Path(__file__).resolve().parents[1]))
