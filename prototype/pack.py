"""Bundle the fixed mechanical revision, independent of in-progress solvers."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/"output"
SAMPLE="""AIR-A   /   B1.3   /   Контрольный образец

Печатать в миллиметрах в ориентации STL. На столе у T1 основание 44,8 × 39 мм,
высота 40 мм. T2 проверяет карман гайки. W ставится под шайбу у М3×50.
Для пробников слайсер оценил расход PLA примерно в 32 г без каймы.

Лист 05 инструкции показывает размеры и проверку образца без питания.
На листе 06 показано, как пропустить винт. Контрольные линии на листах
раскроя должны иметь длину 100 мм. При печати бумаги отключите подгонку.
Это расчётный прототип. Сборка и печать на физическом принтере не проверены.
"""


def build(sample=False):
    key="B1.3-sample" if sample else "B1.3-kit"
    root="AIR-A-"+key+"/"
    out=OUT/("AIR-A-"+key+".zip")
    pdf=OUT/"pdf"/"AIR-A-B1-workshop.pdf"
    files=[pdf]
    mech=OUT/"bench"/"mechanical"
    if sample:
        files.extend(mech/folder/f"{code}.{folder}"
                     for folder in ("stl","step") for code in ("T1","T2","W"))
    else:
        files.extend(path for path in mech.rglob("*") if path.is_file())
        files.extend(sorted((OUT/"bench"/"views").glob("*.png")))
        files.extend(BASE/"prototype"/file for file in (
              "README.md","__init__.py","layout.py","parts.py","geometry.py","louver.py",
              "fit.py","manufacture.py","render_bench.py","slicing.py","sampling.ini",
              "workbook.py","paper.py"))
        files.append(BASE/"research"/"SHELL.md")
        files.extend(sorted(path for path in (BASE/"research").glob("*.py") if not path.name.startswith("test_")))
    hashes=[]
    with ZipFile(out,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        def add(name,data):
            hashes.append(hashlib.sha256(data).hexdigest()+"  "+name)
            z.writestr(root+name,data)
        for file in files:
            if not file.is_file():raise FileNotFoundError(file)
            if sample:
                name=file.name if file==pdf else file.parent.name+"/"+file.name
            else:
                name=file.relative_to(BASE).as_posix()
            add(name,file.read_bytes())
        note=SAMPLE if sample else """AIR-A   /   B1.3   /   Стендовая версия
Начните с output/pdf/AIR-A-B1-workshop.pdf. Пробники T1, T2 и W проверяются без питания.
Модели находятся в output/bench/mechanical, изображения в output/bench/views.
STL в миллиметрах уже ориентированы. Параметрические исходники находятся в prototype.
Для изменения геометрии использованы Python 3.12, CadQuery 2.8, NumPy, trimesh 5,
manifold3d и ezdxf. Ссылки на материалы ранних этапов ведут в основной проект AIR-A.
Испытаний на собранном оборудовании ещё не было. Стенд не предназначен для полёта.
"""
        add("START.txt",note.encode("utf-8"))
        z.writestr(root+"SHA256SUMS.txt","\n".join(hashes)+"\n")
    with ZipFile(out) as z:
        if z.testzip() is not None:raise ValueError("zip integrity")
        for entry in hashes:
            sha,name=entry.split("  ",1)
            if hashlib.sha256(z.read(root+name)).hexdigest()!=sha:raise ValueError(name)
        if len(set(z.namelist()))!=len(files)+2:raise ValueError("duplicated file")
    print(out.name,out.stat().st_size,"bytes",len(files),"files",flush=True)


if __name__=="__main__":
    build(True)
    build()
