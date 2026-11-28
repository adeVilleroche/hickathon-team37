"""End-to-end v4 pipeline.

Stages:
1. embeddings        monolingual Word2Vec models + Procrustes alignment
2. emobank_proxy     EmoBank TF-IDF and cross-lingual embedding regressors
3. tfidf_bridge      French TF-IDF component predicted from the organizers'
                     translation-side features (trained on English rows)
4. emobank_portable  EmoBank regressors on the organizers' English-space NRC features
5. blend             v4 targets: NNLS weights fitted on EmoBank dev human labels;
                     writes the direct submission
6. compare           (optional) regressor-on-proxy vs direct proxy, scored on EmoBank test

Each stage writes ``.stage.json`` with the exact command it ran. A stage is
re-run when its command changes, when an upstream stage re-ran, or when named
in ``--force``; otherwise its outputs are reused.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

STAGES = ("embeddings", "emobank_proxy", "tfidf_bridge", "emobank_portable", "blend", "compare")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--lexicon-dir", type=Path, default=Path("data/lexicons"))
    parser.add_argument("--emobank-path", type=Path, default=Path("data/emobank/emobank.csv"))
    parser.add_argument("--embeddings-dir", type=Path, default=Path("outputs/embeddings_w2v"))
    parser.add_argument("--emobank-dir", type=Path, default=Path("outputs/emobank_w2v"))
    parser.add_argument("--portable-dir", type=Path, default=Path("outputs/emobank_portable"))
    parser.add_argument("--bridge-dir", type=Path, default=Path("outputs/tfidf_bridge"))
    parser.add_argument("--targets-dir", type=Path, default=Path("outputs/targets_v4"))
    parser.add_argument("--model-type", choices=("word2vec", "fasttext"), default="word2vec")
    parser.add_argument("--emb-dim", type=int, default=100)
    parser.add_argument("--pca-dims", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--components",
        nargs="+",
        default=None,
        help="Blend components (lexicon portable_ridge portable_lgbm embedding tfidf). Default: all.",
    )
    parser.add_argument(
        "--tfidf-french",
        action="store_true",
        help="Use dictionary-translated TF-IDF on French rows instead of the bridge.",
    )
    parser.add_argument("--no-tfidf-bridge", action="store_true", help="French rows skip TF-IDF entirely.")
    parser.add_argument("--per-language", action="store_true")
    parser.add_argument("--compare-regressor", action="store_true")
    parser.add_argument("--force", nargs="*", choices=STAGES, default=[])
    return parser.parse_args()


def run_stage(name: str, command: list[str], output_dir: Path, force: bool) -> bool:
    """Run ``command`` unless ``output_dir`` already holds its result. Returns True if it ran."""
    marker = output_dir / ".stage.json"
    if not force and marker.exists():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous.get("command") == command[1:]:
            print(f"[{name}] reusing {output_dir}", flush=True)
            return False
    print(f"[{name}] $ {' '.join(command)}", flush=True)
    subprocess.run(command, check=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"stage": name, "command": command[1:]}, indent=2), encoding="utf-8")
    return True


def main() -> None:
    args = parse_args()
    python = sys.executable
    common = ["--data-dir", str(args.data_dir)]
    if args.max_rows is not None:
        common += ["--max-rows", str(args.max_rows)]
    forced = set(args.force)

    ran = run_stage(
        "embeddings",
        [
            python, "-m", "hickathon_team37.embeddings", *common,
            "--model-type", args.model_type,
            "--lexicon-dir", str(args.lexicon_dir),
            "--output-dir", str(args.embeddings_dir),
            "--dim", str(args.emb_dim),
            "--pca-dims", str(args.pca_dims),
            "--epochs", str(args.epochs),
            "--min-count", str(args.min_count),
            "--workers", str(args.workers),
        ],
        args.embeddings_dir,
        "embeddings" in forced,
    )
    ran = run_stage(
        "emobank_proxy",
        [
            python, "-m", "hickathon_team37.emobank_proxy", *common,
            "--emobank-path", str(args.emobank_path),
            "--embeddings-dir", str(args.embeddings_dir),
            "--output-dir", str(args.emobank_dir),
        ],
        args.emobank_dir,
        ran or "emobank_proxy" in forced,
    )
    use_bridge = not (args.tfidf_french or args.no_tfidf_bridge)
    ran_bridge = False
    if use_bridge:
        ran_bridge = run_stage(
            "tfidf_bridge",
            [
                python, "-m", "hickathon_team37.tfidf_bridge", *common,
                "--emobank-dir", str(args.emobank_dir),
                "--output-dir", str(args.bridge_dir),
            ],
            args.bridge_dir,
            ran or "tfidf_bridge" in forced,
        )
    ran = ran or ran_bridge
    ran_portable = run_stage(
        "emobank_portable",
        [
            python, "-m", "hickathon_team37.emobank_portable", *common,
            "--lexicon-dir", str(args.lexicon_dir),
            "--emobank-path", str(args.emobank_path),
            "--output-dir", str(args.portable_dir),
        ],
        args.portable_dir,
        "emobank_portable" in forced,
    )
    blend = [
        python, "-m", "hickathon_team37.blend_targets",
        "--portable-dir", str(args.portable_dir),
        "--emobank-dir", str(args.emobank_dir),
        "--output-dir", str(args.targets_dir),
    ]
    if args.components:
        blend += ["--components", *args.components]
    if args.tfidf_french:
        blend.append("--tfidf-french")
    elif use_bridge:
        blend += ["--tfidf-bridge-dir", str(args.bridge_dir)]
    if args.per_language:
        blend.append("--per-language")
    ran = run_stage("blend", blend, args.targets_dir, ran or ran_portable or "blend" in forced)

    if args.compare_regressor:
        comparison = args.targets_dir / "regressor"
        run_stage(
            "compare",
            [
                python, "-m", "hickathon_team37.compare_regressor",
                "--data-dir", str(args.data_dir),
                "--portable-dir", str(args.portable_dir),
                "--emobank-dir", str(args.emobank_dir),
                "--targets-dir", str(args.targets_dir),
                "--output", str(comparison / "comparison.json"),
            ],
            comparison,
            ran or "compare" in forced,
        )
    print(f"submission: {args.targets_dir / 'submission_direct.csv'}", flush=True)


if __name__ == "__main__":
    main()
