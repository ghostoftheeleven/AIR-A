"""Bundle the offline protocols, reference budgets and empty measurement forms."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def build(root):
    root = Path(root)
    src = root / "benchtest"
    examples = root / "output" / "bench" / "protocol"
    files = {
        f"benchtest/{f.name}": f
        for f in [src / "README.md", *sorted(src.glob("*.py"))]
        if f.name != "package.py"
    }
    for f in (
        examples / "budget.csv",
        examples / "listening.csv",
        *(
            examples / "sector-10mN" / q
            for q in ["setup.json", "plan.json", "measurements.csv"]
        ),
    ):
        files["forms/" + f.relative_to(examples).as_posix()] = f
    dest = root / "output" / "AIR-A-benchtest.zip"
    members = {key: value.read_bytes() for key, value in files.items()}
    members["SHA256SUMS"] = "".join(
        hashlib.sha256(v).hexdigest() + "  " + k + "\n" for k, v in members.items()
    ).encode()
    with ZipFile(dest, "w") as archive:
        for key, data in members.items():
            entry = ZipInfo(key)
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    with ZipFile(dest) as archive:
        if archive.testzip() is not None or any(
            archive.read(k) != v for k, v in members.items()
        ):
            raise OSError("Zip contents differ")
    return dest


if __name__ == "__main__":
    print(build(Path(__file__).resolve().parents[1]))
