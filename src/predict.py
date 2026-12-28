"""Predict fitted temperatures for supplied peak-normalized spectra."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .models import MODELS, Regressor
from .screening import GuardedRidge, PERCENTILES
from .spectra import DATA, evaluation, training, validate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="Headerless CSV, 51 normalized channels per row")
    group.add_argument("--row", type=int, help="1-based position in the 198-spectrum test subset")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--model", choices=MODELS, default="ridge")
    parser.add_argument("--screen", type=int, choices=PERCENTILES,
                        help="Ridge only: review above a training OOF distance percentile")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.screen and args.model != "ridge":
        parser.error("--screen requires --model ridge")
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
    header = ["source_row", "model", "Trot_K", "Tvib_K"]
    if args.screen:
        guard = GuardedRidge().fit(train)
        policy = f"p{args.screen}"
        checks = guard.predict(x, policy)
        result = checks.prediction
        header += ["decision", "distance", "limit", "outside_channels",
                   "Trot_low_K", "Trot_high_K", "Tvib_low_K", "Tvib_high_K"]
    else:
        result = Regressor(args.model).fit(train[:, :51], train[:, 53:55]).predict(x)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(header)
        for i, (row, (rot, vib)) in enumerate(zip(ids, result)):
            values = [row, args.model, rot, vib]
            if args.screen:
                dr, dv = guard.half_width
                values += ["review" if checks.review[i] else "keep", checks.distance[i],
                           guard.limits[policy], checks.outside[i],
                           rot - dr, rot + dr, vib - dv, vib + dv]
            out.writerow(values)
    print(f"Wrote {len(result)} predictions to {args.out}")


if __name__ == "__main__":
    main()
