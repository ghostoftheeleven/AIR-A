"""Verified portable kits. Only workshop solids and data, never machine files."""

import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "output"
KIT = OUT / "bench" / "banks"
SAMPLE = """AIR-A   /   B1.4   /   T3
Две группы по три канала, без питания и без газа.
Смотрите лист 02 в инструкции. Печатный размер 39,8 × 39 × 40 мм.
STL и STEP в мм. STL ориентирован на столе. GLB для осмотра в метрах.
Расход по расчёту слайсера около 27,5 г PLA. Реальной печати не было.
"""
GUIDE = """# AIR-A · Стенд B1.4

[Инструкция и девять шаблонов](output/pdf/AIR-A-B1.4-workshop.pdf) · [Методика, ограничения и команды](banks/README.md).

Для примерки без питания достаточно образца [T3](output/bench/banks/stl/T3.stl). Для сборки см. [основу B1.3](output/pdf/AIR-A-B1-workshop.pdf) и [состав](output/bench/mechanical/BOM.csv). Две детали на выходе B заменить по инструкции B1.4. Кассета Q4 и один из листов G4 занимают места Q и G1. Остальные печатные детали основы тоже вложены в этот архив.

[Готовая сборка](output/bench/banks/AIR-A-B1.4.glb) · [Сменные детали](output/bench/banks/Q4-G4P.glb) · [Тяга и звук](benchtest/README.md).

Все испытания пока цифровые. Оборудование не подключается к программам анализа. Полётная версия требует другого способа изготовления.
"""


def content(sample):
    pdf = OUT / "pdf" / "AIR-A-B1.4-workshop.pdf"
    if sample:
        files = [pdf, KIT / "T3.glb", KIT / "step" / "T3.step", KIT / "stl" / "T3.stl"]
        return {
            **{item.name: item.read_bytes() for item in files},
            "START.txt": SAMPLE.encode("utf-8"),
        }
    paths = [
        pdf,
        OUT / "pdf" / "AIR-A-B1-workshop.pdf",
        BASE / "motion" / "__init__.py",
        BASE / "motion" / "strips.py",
    ]
    paths.extend(
        x
        for x in KIT.rglob("*")
        if x.is_file()
        and x.suffix
        in (".stl", ".glb", ".step", ".json", ".csv", ".svg", ".dxf", ".png")
    )
    mech = OUT / "bench" / "mechanical"
    paths.extend(
        x
        for x in mech.rglob("*")
        if x.is_file() and x.suffix in (".stl", ".step", ".dxf", ".svg", ".csv")
    )
    for mod in ("banks", "benchtest"):
        paths.extend((BASE / mod).glob("*.py"))
        paths.append(BASE / mod / "README.md")
    paths.extend(
        p for p in (BASE / "research").glob("*.py") if not p.name.startswith("test_")
    )
    paths.extend(
        BASE / "prototype" / name
        for name in (
            "__init__.py",
            "manufacture.py",
            "parts.py",
            "layout.py",
            "fit.py",
            "paper.py",
            "geometry.py",
            "louver.py",
            "sampling.ini",
            "slicing.py",
        )
    )
    content = {p.relative_to(BASE).as_posix(): p.read_bytes() for p in paths}
    if len(paths) != len(content):
        raise ValueError("Duplicate kit path")
    return {**content, "README.md": GUIDE.encode("utf-8")}


def build(sample=False):
    title = "AIR-A-B1.4-" + ("sample" if sample else "kit")
    target = OUT / (title + ".zip")
    files = content(sample)
    files["SHA256SUMS"] = (
        "".join(
            f"{sha256(data).hexdigest()}  {name}\n"
            for name, data in sorted(files.items())
        )
    ).encode()
    with ZipFile(target, "w") as z:
        for name, data in sorted(files.items()):
            entry = ZipInfo(title + "/" + name, (2026, 12, 26, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=5)
    with TemporaryDirectory() as tmp, ZipFile(target) as z:
        if z.testzip() is not None:
            raise ValueError("Damaged archive")
        z.extractall(tmp)
        for name, expected in files.items():
            actual = Path(tmp) / title / name
            if actual.read_bytes() != expected:
                raise ValueError(name)
            if actual.suffix == ".md":
                for ref in re.findall(r"\]\(([^)]+)\)", actual.read_text()):
                    if (
                        not ref.startswith(("http:", "https:"))
                        and not (actual.parent / ref).exists()
                    ):
                        raise ValueError((name, ref))
    print(target.name, len(files), target.stat().st_size, flush=True)


if __name__ == "__main__":
    build(True)
    build()
