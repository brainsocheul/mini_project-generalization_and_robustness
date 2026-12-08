"""Download the four public datasets into data/raw/ and verify checksums.

A. Istanbul 2019  - UCI #470 (CC BY 4.0), feature matrix, 252 subjects x 3 /a/ recordings
B. Oxford         - UCI #174 (CC BY 4.0), feature matrix, 32 subject IDs x ~6 recordings
C. Italian PVS    - IEEE DataPort open access (CC BY 4.0), raw audio.
                    The original page needs a (free) IEEE login, so this script uses the
                    public Hugging Face mirror (birgermoell/Italian_Parkinsons_Voice_and_Speech).
                    The zip's SHA-256 matches the mirror's LFS object id; it has not been
                    compared byte-for-byte with the IEEE DataPort original.
D. Replicated      - UCI #489 (CC BY 4.0), feature matrix, 80 subjects x 3 /a/ recordings

Raw data is never committed (see .gitignore). Run:  python scripts/00_download_data.py
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SOURCES = {
    "istanbul2019": {
        "url": "https://archive.ics.uci.edu/static/public/470/parkinson+s+disease+classification.zip",
        "sha256": "f161da296e4d6adbf8cc2f5d78c9b9c924f7dcd290b6f4c27424841df644e991",
    },
    "oxford": {
        "url": "https://archive.ics.uci.edu/static/public/174/parkinsons.zip",
        "sha256": "9baccfbcdac15d6d9347b37c2a352fb31d65c52e367df5a47d7543a55c75b0ab",
    },
    "naranjo": {
        "url": "https://archive.ics.uci.edu/static/public/489/parkinson+dataset+with+replicated+acoustic+features.zip",
        "sha256": "d82f569bacd50b9f49f6d59e9155a3c318c08e50b137b09423ea5eeed2c92ef5",
    },
    "italian_pvs": {
        "url": (
            "https://huggingface.co/datasets/birgermoell/Italian_Parkinsons_Voice_and_Speech/"
            "resolve/main/italian_parkinson/Italian%20Parkinson's%20Voice%20and%20speech.zip"
        ),
        "sha256": "3c4cd221345f7a81f0eeaceedf44dedbfd33b08ecd18ab5a3307edefcfbacfed",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, url: str, expected: str) -> Path:
    dest_dir = RAW / name
    dest_dir.mkdir(parents=True, exist_ok=True)
    zpath = dest_dir / f"{name}.zip"
    if not zpath.exists() or sha256(zpath) != expected:
        print(f"[{name}] downloading ...")
        with urllib.request.urlopen(url) as r, zpath.open("wb") as f:
            shutil.copyfileobj(r, f)
    got = sha256(zpath)
    if got != expected:
        sys.exit(f"[{name}] checksum mismatch: {got}")
    print(f"[{name}] checksum ok")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest_dir)
    return dest_dir


def extract_rar(rar: Path) -> None:
    """Istanbul 2019 ships its CSV inside a .rar inside the zip."""
    csv = rar.with_suffix(".csv")
    if csv.exists():
        return
    for cmd in (["bsdtar", "-xf", str(rar), "-C", str(rar.parent)],
                ["unrar", "x", "-o+", str(rar), str(rar.parent) + "/"],
                ["7z", "x", "-y", f"-o{rar.parent}", str(rar)]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, check=True)
            return
    sys.exit("Need bsdtar (libarchive-tools), unrar or 7z to open pd_speech_features.rar")


def main() -> None:
    for name, s in SOURCES.items():
        d = fetch(name, s["url"], s["sha256"])
        if name == "istanbul2019":
            extract_rar(d / "pd_speech_features.rar")
    print("done ->", RAW)


if __name__ == "__main__":
    main()
