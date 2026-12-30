"""Build a CC BY 4.0 derived spectrum table from Myers (Zenodo 10694309)."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import re
import zipfile

import numpy as np


def rebin(wave, intensities):
    if not (np.isfinite(wave).all() and np.isfinite(intensities).all()
            and np.all(np.diff(wave) > 0)):
        raise ValueError("Invalid spectrum")
    edges = np.linspace(365, 385, 52)
    count = np.histogram(wave, edges)[0]
    if count.min() == 0:
        raise ValueError("Missing channels")
    return np.histogram(wave, edges, weights=intensities)[0]/count


SHA = {"Power": "273ad5671bc65d4ac8d6cbd4a0dbd01411b4ffb6e500fd5dc5d99cc11d5fd7bd",
       "Admixture": "f4912d748b0ead2f0c68e1f3c5a40db44cedb5bc16dfb1feece9aa63f2ef072f"}


def convert(folder, dest):
    rows = []
    for kind, digest in SHA.items():
        content = (folder / f"{kind} sweep.zip").read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Unexpected Zenodo file")
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            for file in sorted(z.namelist()):
                match = re.fullmatch(r"([0-9.]+)_ N2 ([0-9.]+) W ([123])\.spa", Path(file).name)
                if match is None:
                    raise ValueError(file)
                wave, intensity = np.loadtxt(io.BytesIO(z.read(file)), skiprows=1).T
                areas = []
                for left, right in [(333, 338), (390, 392)]:
                    mask = (wave >= left) & (wave <= right)
                    areas.append(np.trapezoid(intensity[mask], wave[mask]))
                rows.append([kind, *match.groups(), *areas, *rebin(wave, intensity)])
    with dest.open("w", encoding="utf8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["sweep", "level", "power", "repeat", "area_n2", "area_ion"]+[f"bin{i}" for i in range(51)])
        out.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("build/cost.csv"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    convert(args.folder, args.out)
