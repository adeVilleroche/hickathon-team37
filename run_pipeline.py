"""Build the v8 submission (valence 0.57 / arousal 0.51 on the leaderboard).

Examples:
    uv run python run_pipeline.py --n-rows 10000      # demo on the first 2,500 rows of each source
    uv run python run_pipeline.py --workers 8         # full data -> outputs/full/submission/submission.csv

Stage outputs are cached; ``--force STAGE ...`` reruns stages (and everything downstream).
``--track-emissions`` (needs ``uv sync --group carbon``) estimates the run's energy and
CO2e with CodeCarbon, offline, and writes ``emissions.csv`` into the run directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hickathon_team37.config import PipelineConfig
from hickathon_team37.pipeline import STAGE_NAMES, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-rows", type=int, default=None, help="run on this many rows per split: the first n/4 of each source")
    parser.add_argument("--workers", type=int, default=8, help="CPU workers (use 1 for bit-reproducible Word2Vec)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="parent of the run directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--track-emissions", action="store_true", help="estimate energy/CO2e with CodeCarbon (offline, France grid)"
    )
    parser.add_argument("--force", nargs="*", choices=STAGE_NAMES, default=[], help="stages to rerun even if cached")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig(
        data_dir=args.data_dir, output_root=args.output_dir, n_rows=args.n_rows, seed=args.seed, workers=args.workers
    )
    if not args.track_emissions:
        run_pipeline(cfg, force=args.force)
        return
    from codecarbon import OfflineEmissionsTracker

    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    tracker = OfflineEmissionsTracker(
        project_name="hickathon-team37", country_iso_code="FRA", output_dir=str(cfg.run_dir), log_level="warning"
    )
    tracker.start()
    try:
        run_pipeline(cfg, force=args.force)
    finally:
        tracker.stop()


if __name__ == "__main__":
    main()
