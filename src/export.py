"""Write interoperable CSVs and an offline study page from the same records."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def publish(data, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    preview = {}
    for name, rows in data.items():
        if hasattr(rows, "to_dict"):
            rows = rows.to_dict("records")
        if not rows or not name.isidentifier():
            raise ValueError("Expected a named, non-empty result table")
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        if name not in ("paths", "rolling", "trials", "by_group", "spatial_lots"):
            preview[name] = rows
    payload = json.dumps(preview, default=lambda v: v.item() if isinstance(v, np.generic)
                         else str(v), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("study.html").read_text(encoding="utf-8")
    html = template.replace("@@TABLES@@", payload.replace("<", "\\u003c"))
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")


def run(make_tables):
    parser = argparse.ArgumentParser(description=make_tables.__module__)
    parser.add_argument("--out", default="build/study", type=Path)
    args = parser.parse_args()
    publish(make_tables(), args.out)
    print(f"Saved {args.out / 'index.html'} and CSV tables.")
