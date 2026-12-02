"""Reassemble the original Room D archive and verify its frozen SHA-256."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "SHA256.json").read_text(encoding="utf-8"))

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    target = ROOT / "mono_D.npz"
    if not target.exists() or digest(target) != MANIFEST[target.name]:
        parts = sorted((ROOT / "parts").glob("mono_D.npz.part*"))
        if len(parts) != 15 or [p.name for p in parts] != [f"mono_D.npz.part{i:03d}" for i in range(15)]:
            raise RuntimeError("Missing or unexpected archive parts")
        temporary = target.with_suffix(".npz.tmp")
        try:
            with temporary.open("wb") as out:
                for part in parts:
                    with part.open("rb") as src:
                        shutil.copyfileobj(src, out)
            if digest(temporary) != MANIFEST[target.name]:
                raise RuntimeError("Archive SHA-256 mismatch")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    for name, expected in MANIFEST.items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f"SHA-256 mismatch: {name}")
        print(f"OK: {name} — {expected}")

if __name__ == "__main__":
    main()
