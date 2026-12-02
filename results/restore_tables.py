"""Restore the two original episode CSVs from byte-exact archive chunks."""
from pathlib import Path
import hashlib
import shutil

ROOT = Path(__file__).resolve().parent / "tables"
EXPECTED = {
    "episodes_s11.csv": "df09b26b7f17a5fc19b7b37f39498433f87425bbc9f7efbeafee07f83add7969",
    "episodes_s23.csv": "e9e279fd338025ac9486edd01485652fe57ff93271309a81b3a5bd5357ce1698",
}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    for name, expected in EXPECTED.items():
        target = ROOT / name
        if not target.exists() or digest(target) != expected:
            parts = [ROOT / "parts" / f"{name}.part{i:03d}" for i in range(3)]
            if not all(p.is_file() for p in parts):
                raise RuntimeError(f"Missing parts for {name}")
            temporary = target.with_suffix(".csv.tmp")
            try:
                with temporary.open("wb") as out:
                    for part in parts:
                        with part.open("rb") as src:
                            shutil.copyfileobj(src, out)
                if digest(temporary) != expected:
                    raise RuntimeError(f"SHA-256 mismatch: {name}")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"OK: {name} — {expected}")

if __name__ == "__main__":
    main()
