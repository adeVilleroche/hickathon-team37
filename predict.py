"""Inference from the saved checkpoint on the first 10,000 rows of a competition CSV.

Examples:
    uv run python predict.py                                  # first 10,000 rows of data/x_test_final.csv
    uv run python predict.py --csv data/x_train_final.csv     # same on the train file

Needs a finished full run (``outputs/full``, from ``run_pipeline.py``); nothing is trained here.
Writes ``outputs/inference/predictions.csv`` (``id`` + the two target columns).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from hickathon_team37.inference import Checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=Path("data/x_test_final.csv"), help="competition CSV to score")
    parser.add_argument("--nrows", type=int, default=10000, help="rows read from the top of the file")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/full"), help="run directory of a full run")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="holds lexicons/ (French->English dictionary)")
    parser.add_argument("--out", type=Path, default=Path("outputs/inference/predictions.csv"))
    args = parser.parse_args()

    start = time.time()
    checkpoint = Checkpoint(args.checkpoint, args.data_dir / "lexicons")
    print(f"loaded checkpoint {args.checkpoint} in {time.time() - start:.0f}s", flush=True)

    df = pd.read_csv(args.csv, nrows=args.nrows)
    sources = df["source"].value_counts().to_dict() if "source" in df else "no source column: NRC-feature components only"
    print(f"read {len(df)} rows from {args.csv}: {sources}", flush=True)

    predictions = checkpoint.predict(df)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out, index=False)
    print(predictions.drop(columns="id").describe().round(4), flush=True)
    print(f"wrote {args.out} ({len(predictions)} rows) in {time.time() - start:.0f}s total", flush=True)


if __name__ == "__main__":
    main()
