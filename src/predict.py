"""Predict fitted temperatures for supplied peak-normalized spectra."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .models import MODELS, Regressor
from .spectra import DATA, evaluation, training, validate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="Headerless CSV, 51 normalized channels per row")
    group.add_argument("--row", type=int, help="1-based position in the 198-spectrum test subset")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--model", choices=MODELS, default="ridge")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.suffix.lower() != ".csv":
        parser.error("--out must be a new .csv file")
    train, _ = training(args.data)
    if args.input:
        x = np.loadtxt(args.input, delimiter=",", ndmin=2)
        ids = range(1, len(x) + 1)
    else:
        test, ids = evaluation(train, "test", args.data)
        if not 1 <= args.row <= len(ids):
            parser.error(f"--row must be in 1..{len(ids)}")
        selection = slice(args.row - 1, args.row)
        x, ids = test[selection, :51], ids[selection]
    validate(x)
    result = Regressor(args.model).fit(train[:, :51], train[:, 53:55]).predict(x)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["source_row", "model", "Trot_K", "Tvib_K"])
        for row, (rot, vib) in zip(ids, result):
            out.writerow([row, args.model, rot, vib])
    print(f"Wrote {len(result)} predictions to {args.out}")


if __name__ == "__main__":
    main()
