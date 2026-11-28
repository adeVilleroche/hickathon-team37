from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the EmoBank + cross-lingual Word2Vec proxy pipeline end to end."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--lexicon-dir", type=Path, default=Path("data/lexicons"))
    parser.add_argument(
        "--lexicon-targets-dir", type=Path, default=Path("outputs/v2_targets")
    )
    parser.add_argument("--embeddings-dir", type=Path, default=Path("outputs/embeddings"))
    parser.add_argument("--emobank-dir", type=Path, default=Path("outputs/emobank"))
    parser.add_argument("--targets-v3-dir", type=Path, default=Path("outputs/targets_v3"))
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/full_run_v3"))
    parser.add_argument("--emobank-path", type=Path, default=Path("data/emobank/emobank.csv"))
    parser.add_argument("--force-lexicon", action="store_true")
    parser.add_argument("--skip-honest", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--emb-dim", type=int, default=100)
    parser.add_argument("--pca-dims", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=1000)
    parser.add_argument("--cv-folds", type=int, default=1)
    parser.add_argument("--nthread", type=int, default=16)
    parser.add_argument("--direct-weight", type=float, default=0.0)
    return parser.parse_args()


def run(command: list[str]) -> None:
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    python = sys.executable
    common = ["--data-dir", str(args.data_dir)]
    if args.max_rows is not None:
        common.extend(["--max-rows", str(args.max_rows)])

    train_targets = args.lexicon_targets_dir / "train_targets.csv"
    test_targets = args.lexicon_targets_dir / "test_targets.csv"
    if args.force_lexicon or not (train_targets.exists() and test_targets.exists()):
        run(
            [
                python,
                "-m",
                "hickathon_team37.lexicon_targets",
                *common,
                "--lexicon-dir",
                str(args.lexicon_dir),
                "--output-dir",
                str(args.lexicon_targets_dir),
                "--workers",
                str(args.workers),
            ]
        )
    else:
        print(f"reusing lexicon targets in {args.lexicon_targets_dir}", flush=True)

    run(
        [
            python,
            "-m",
            "hickathon_team37.embeddings",
            *common,
            "--lexicon-dir",
            str(args.lexicon_dir),
            "--output-dir",
            str(args.embeddings_dir),
            "--dim",
            str(args.emb_dim),
            "--pca-dims",
            str(args.pca_dims),
            "--epochs",
            str(args.epochs),
            "--min-count",
            str(args.min_count),
            "--workers",
            str(args.workers),
        ]
    )
    run(
        [
            python,
            "-m",
            "hickathon_team37.emobank_proxy",
            *common,
            "--emobank-path",
            str(args.emobank_path),
            "--embeddings-dir",
            str(args.embeddings_dir),
            "--output-dir",
            str(args.emobank_dir),
        ]
    )
    run(
        [
            python,
            "-m",
            "hickathon_team37.hybrid_targets",
            "--lexicon-targets-dir",
            str(args.lexicon_targets_dir),
            "--emobank-dir",
            str(args.emobank_dir),
            "--output-dir",
            str(args.targets_v3_dir),
        ]
    )
    run(
        [
            python,
            "-m",
            "hickathon_team37.train_xgb",
            *common,
            "--targets-dir",
            str(args.targets_v3_dir),
            "--output-dir",
            str(args.run_dir),
            "--sample-submission",
            str(args.data_dir / "y_test_zero.csv"),
            "--target-version",
            "v3",
            "--embeddings-dir",
            str(args.embeddings_dir),
            "--calibration-json",
            str(args.emobank_dir / "calibration.json"),
            "--max-rounds",
            str(args.max_rounds),
            "--cv-folds",
            str(args.cv_folds),
            "--nthread",
            str(args.nthread),
        ]
    )
    if not args.skip_honest:
        run(
            [
                python,
                "run_honest.py",
                *common,
                "--targets-dir",
                str(args.targets_v3_dir),
                "--output",
                str(args.run_dir / "honest_submission.csv"),
                "--predictions",
                str(args.run_dir / "honest_predictions.csv"),
                "--from-predictions",
                str(args.run_dir / "predictions.csv"),
                "--target-version",
                "v3",
                "--embeddings-dir",
                str(args.embeddings_dir),
                "--calibration-json",
                str(args.emobank_dir / "calibration.json"),
                "--max-rounds",
                str(args.max_rounds),
                "--cv-folds",
                str(args.cv_folds),
                "--nthread",
                str(args.nthread),
                "--direct-weight",
                str(args.direct_weight),
            ]
        )


if __name__ == "__main__":
    main()
