"""End-to-end pipeline (v4 blend, v5 final submission, optional v6 chunk scoring).

Stages:
1. embeddings        monolingual Word2Vec models + Procrustes alignment
2. emobank_proxy     EmoBank TF-IDF and cross-lingual embedding regressors
3. tfidf_bridge      French TF-IDF component predicted from the organizers'
                     translation-side features (trained on English rows)
4. emobank_portable  EmoBank regressors on the organizers' English-space NRC features
5. blend             v4 targets: NNLS weights fitted on EmoBank dev human labels;
                     writes the direct submission
6. compare           (optional) regressor-on-proxy vs direct proxy, scored on EmoBank test
7. sentence_lexicon  native-language sentence lexicon scores for the test split
8. final             v5 submission: valence = equal average of the v3 recipe and v4,
                     arousal = v4; EmoBank dev mean/std (outputs/final/submission.csv)
With --chunked (Phase 3):
9. chunk_scores      EmoBank models applied per sentence, word-weighted per speech
10. blend_v6         v4 blend with chunk-level embedding/TF-IDF (test split)
11. final_v6         the v5 combination built on v6 (outputs/final_v6/submission.csv)
With --teacher-v7 (Bet 1):
12. teacher_v7       stacked EmoBank teacher (word+char TF-IDF, SIF, portable+punctuation)
                     applied per sentence (outputs/targets_v7)
13. final_v7         the v5 combination built on the teacher (outputs/final_v7/submission.csv)
With --parlasent-v8 (needs --chunked and --teacher-v7 outputs, and data/parlasent):
14. parlasent_v8     valence stack (v3 recipe, v7 teacher, in-domain TF-IDF) weighted on ParlaSent labels
15. final_v8         v8 valence + v6 arousal (outputs/final_v8/submission.csv)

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

STAGES = (
    "embeddings", "emobank_proxy", "tfidf_bridge", "emobank_portable", "blend", "compare",
    "sentence_lexicon", "final", "chunk_scores", "blend_v6", "final_v6", "teacher_v7", "final_v7",
    "parlasent_v8", "final_v8",
)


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
    parser.add_argument("--sentence-lexicon-dir", type=Path, default=Path("outputs/components"))
    parser.add_argument("--final-dir", type=Path, default=Path("outputs/final"))
    parser.add_argument("--valence-v3-share", type=float, default=0.5)
    parser.add_argument("--chunked", action="store_true", help="also build v6 (Phase 3 chunk-level scoring)")
    parser.add_argument("--chunk-dir", type=Path, default=Path("outputs/chunk_scores"))
    parser.add_argument("--targets-v6-dir", type=Path, default=Path("outputs/targets_v6"))
    parser.add_argument("--final-v6-dir", type=Path, default=Path("outputs/final_v6"))
    parser.add_argument("--teacher-v7", action="store_true", help="also build v7 (stronger stacked EmoBank teacher)")
    parser.add_argument("--targets-v7-dir", type=Path, default=Path("outputs/targets_v7"))
    parser.add_argument("--final-v7-dir", type=Path, default=Path("outputs/final_v7"))
    parser.add_argument("--parlasent-v8", action="store_true", help="also build v8 (ParlaSent-weighted valence)")
    parser.add_argument("--parlasent-dir", type=Path, default=Path("data/parlasent"))
    parser.add_argument("--targets-v8-dir", type=Path, default=Path("outputs/targets_v8"))
    parser.add_argument("--final-v8-dir", type=Path, default=Path("outputs/final_v8"))
    parser.add_argument("--force", nargs="*", choices=STAGES, default=[])
    return parser.parse_args()


PERFORMANCE_FLAGS = {"--workers", "--nthread"}


def cache_key(arguments: list[str]) -> list[str]:
    """Command arguments minus performance-only flags (worker counts change speed, not the recipe)."""
    key: list[str] = []
    skip = False
    for argument in arguments:
        if skip:
            skip = False
        elif argument in PERFORMANCE_FLAGS:
            skip = True
        else:
            key.append(argument)
    return key


def run_stage(name: str, command: list[str], output_dir: Path, force: bool) -> bool:
    """Run ``command`` unless ``output_dir`` already holds its result. Returns True if it ran."""
    marker = output_dir / ".stage.json"
    if not force and marker.exists():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if cache_key(previous.get("command", [])) == cache_key(command[1:]):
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
    ran_upstream = ran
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
    lexicon_file = args.sentence_lexicon_dir / "sentence_lexicon_test.csv"
    lexicon_cmd = [
        python, "-m", "hickathon_team37.sentence_lexicon",
        "--data-dir", str(args.data_dir),
        "--lexicon-dir", str(args.lexicon_dir),
        "--output", str(lexicon_file),
        "--workers", str(args.workers),
    ]
    if args.max_rows is not None:
        lexicon_cmd += ["--max-rows", str(args.max_rows)]
    ran_lexicon = run_stage("sentence_lexicon", lexicon_cmd, args.sentence_lexicon_dir, "sentence_lexicon" in forced)

    def final_command(targets_dir: Path, output_dir: Path) -> list[str]:
        return [
            python, "-m", "hickathon_team37.final_submission",
            "--data-dir", str(args.data_dir),
            "--v4-dir", str(targets_dir),
            "--v3-lexicon", str(lexicon_file),
            "--emobank-dir", str(args.emobank_dir),
            "--valence-v3-share", str(args.valence_v3_share),
            "--output-dir", str(output_dir),
        ]

    run_stage("final", final_command(args.targets_dir, args.final_dir), args.final_dir, ran or ran_lexicon or "final" in forced)
    print(f"submission (v5): {args.final_dir / 'submission.csv'}", flush=True)

    if args.chunked:
        ran_chunks = run_stage(
            "chunk_scores",
            [
                python, "-m", "hickathon_team37.chunk_scores",
                "--data-dir", str(args.data_dir),
                "--lexicon-dir", str(args.lexicon_dir),
                "--embeddings-dir", str(args.embeddings_dir),
                "--emobank-dir", str(args.emobank_dir),
                "--output-dir", str(args.chunk_dir),
            ],
            args.chunk_dir,
            ran_upstream or "chunk_scores" in forced,
        )
        blend_v6 = [
            *[str(args.targets_v6_dir) if value == str(args.targets_dir) else value for value in blend],
            "--chunk-dir", str(args.chunk_dir),
            "--splits", "test",
        ]
        ran_v6 = run_stage("blend_v6", blend_v6, args.targets_v6_dir, ran or ran_chunks or "blend_v6" in forced)
        run_stage(
            "final_v6",
            final_command(args.targets_v6_dir, args.final_v6_dir),
            args.final_v6_dir,
            ran_v6 or ran_lexicon or "final_v6" in forced,
        )
        print(f"submission (v6): {args.final_v6_dir / 'submission.csv'}", flush=True)

    if args.teacher_v7:
        teacher = [
            python, "-m", "hickathon_team37.emobank_teacher",
            "--data-dir", str(args.data_dir),
            "--lexicon-dir", str(args.lexicon_dir),
            "--emobank-path", str(args.emobank_path),
            "--embeddings-dir", str(args.embeddings_dir),
            "--reference", str(args.emobank_dir / "calibration.json"),
            "--output-dir", str(args.targets_v7_dir),
        ]
        if args.max_rows is not None:
            teacher += ["--max-rows", str(args.max_rows)]
        ran_teacher = run_stage("teacher_v7", teacher, args.targets_v7_dir, ran_upstream or "teacher_v7" in forced)
        run_stage(
            "final_v7",
            final_command(args.targets_v7_dir, args.final_v7_dir),
            args.final_v7_dir,
            ran_teacher or ran_lexicon or "final_v7" in forced,
        )
        print(f"submission (v7): {args.final_v7_dir / 'submission.csv'}", flush=True)

    if args.parlasent_v8:
        ran_v8 = run_stage(
            "parlasent_v8",
            [
                python, "-m", "hickathon_team37.parlasent_valence",
                "--data-dir", str(args.data_dir),
                "--lexicon-dir", str(args.lexicon_dir),
                "--parlasent-dir", str(args.parlasent_dir),
                "--emobank-path", str(args.emobank_path),
                "--embeddings-dir", str(args.embeddings_dir),
                "--emobank-dir", str(args.emobank_dir),
                "--portable-dir", str(args.portable_dir),
                "--blend-dir", str(args.targets_v6_dir),
                "--teacher-dir", str(args.targets_v7_dir),
                "--chunk-dir", str(args.chunk_dir),
                "--bridge-dir", str(args.bridge_dir),
                "--v3-lexicon", str(lexicon_file),
                "--output-dir", str(args.targets_v8_dir),
            ],
            args.targets_v8_dir,
            ran_upstream or "parlasent_v8" in forced,
        )
        run_stage(
            "final_v8",
            [*final_command(args.targets_v6_dir, args.final_v8_dir), "--valence-from", str(args.targets_v8_dir / "test_targets.csv")],
            args.final_v8_dir,
            ran_v8 or "final_v8" in forced,
        )
        print(f"submission (v8): {args.final_v8_dir / 'submission.csv'}", flush=True)


if __name__ == "__main__":
    main()
