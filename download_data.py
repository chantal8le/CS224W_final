"""Download the public PhysioNet/CinC 2019 sepsis training data.

The data are open access (CC BY 4.0, no PhysioNet account needed):
https://physionet.org/content/challenge-2019/1.0.0/

This script downloads all 40,336 patient files (hospital A: 20,336, hospital
B: 20,000) and packs them into one ZIP in the layout make_split.py expects:

    training/training_setA/p000001.psv
    ...
    training/training_setB/p100001.psv

Downloads run in parallel and are cached in data/raw/, so if the script is
interrupted, running it again only fetches the missing files. It uses only
the Python standard library, so it works the same on a laptop and in Colab.

Usage:
  python download_data.py                       # writes PhysioNet_2019_Full_Training_Data.zip
  python make_split.py PhysioNet_2019_Full_Training_Data.zip
"""

from __future__ import annotations

import argparse
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = "https://physionet.org/files/challenge-2019/1.0.0/training"
EXPECTED = {"training_setA": 20336, "training_setB": 20000}
ROOT = Path(__file__).resolve().parent


def fetch(url: str, retries: int = 4) -> bytes:
    """GET a URL, retrying a few times on network errors."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == retries - 1:
                raise
    raise RuntimeError("unreachable")


def list_files(base_url: str, folder: str) -> list[str]:
    """Read the directory listing page and return the .psv file names in it."""
    html = fetch(f"{base_url}/{folder}/").decode("utf-8", errors="replace")
    return sorted(set(re.findall(r'href="(p\d+\.psv)"', html)))


def download_folder(base_url: str, folder: str, cache: Path, workers: int) -> list[Path]:
    """Download every .psv file of one hospital into the cache, skipping files already there."""
    names = list_files(base_url, folder)
    out_dir = cache / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [n for n in names if not (out_dir / n).is_file()]
    print(f"{folder}: {len(names)} files listed, {len(names) - len(missing)} cached, {len(missing)} to download")

    def get(name: str) -> None:
        """Download one file, writing it under its final name only when complete."""
        data = fetch(f"{base_url}/{folder}/{name}")
        tmp = out_dir / (name + ".part")
        tmp.write_bytes(data)
        tmp.rename(out_dir / name)   # only complete files get their final name

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, _ in enumerate(pool.map(get, missing), start=1):
            if k % 2000 == 0 or k == len(missing):
                print(f"  {folder}: {k}/{len(missing)}")
    return [out_dir / n for n in names]


def main() -> None:
    """Download both hospitals, check the file counts, and write the ZIP."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "PhysioNet_2019_Full_Training_Data.zip", help="ZIP file to write")
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "raw", help="where downloaded files are kept")
    parser.add_argument("--workers", type=int, default=16, help="parallel downloads")
    parser.add_argument("--base-url", default=BASE_URL, help=argparse.SUPPRESS)
    args = parser.parse_args()

    files = {folder: download_folder(args.base_url, folder, args.cache, args.workers) for folder in EXPECTED}
    for folder, expected in EXPECTED.items():
        if len(files[folder]) != expected:
            print(f"warning: {folder} has {len(files[folder])} files, expected {expected}")

    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder, paths in files.items():
            for path in paths:
                zf.write(path, arcname=f"training/{folder}/{path.name}")
    print(f"wrote {args.out} ({sum(len(p) for p in files.values())} stays)")


if __name__ == "__main__":
    main()
