"""Build the v8 submission (valence 0.57 / arousal 0.51 on the leaderboard).

Examples:
    uv run python run_pipeline.py --n-rows 10000      # demo on a 10k-row stratified sample
    uv run python run_pipeline.py --workers 8         # full data -> outputs/full/submission/submission.csv

Stage outputs are cached; ``--force STAGE ...`` reruns stages (and everything downstream).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hickathon_team37.config import PipelineConfig
from hickathon_team37.pipeline import STAGE_NAMES, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-rows", type=int, default=None, help="run on a stratified sample of this many rows per split")
    parser.add_argument("--workers", type=int, default=8, help="CPU workers (use 1 for bit-reproducible Word2Vec)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="parent of the run directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", nargs="*", choices=STAGE_NAMES, default=[], help="stages to rerun even if cached")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig(
        data_dir=args.data_dir, output_root=args.output_dir, n_rows=args.n_rows, seed=args.seed, workers=args.workers
    )
    run_pipeline(cfg, force=args.force)


if __name__ == "__main__":
    main()
