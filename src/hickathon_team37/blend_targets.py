"""v4 pseudo-targets: blend components with weights fitted on human labels.

Each component (NRC lexicon mean, portable EmoBank models, cross-lingual
embedding model, TF-IDF model) is first affinely calibrated to the EmoBank
label scale on the dev split. Non-negative blend weights are then fitted on
EmoBank dev against the human valence/arousal labels and checked on EmoBank
test, which no component or weight saw. The v3 weights were hand-set; these are
measured.

The blended competition values are finally rescaled to the EmoBank dev mean
and standard deviation (CCC penalises location and scale; this is the
calibration used by the 0.55 leaderboard submission). ``--per-language``
standardises French and English rows separately first.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from hickathon_team37.metrics import apply_affine, calibrate_to_reference, ccc, fit_affine_calibration

AXES = ("valence", "arousal")
V4_TARGET_COLUMNS = ("proxy_valence_v4", "proxy_arousal_v4")
SUBMISSION_TARGETS = ("valence_chunks_weighted_mean", "arousal_chunks_weighted_mean")
FRENCH_SOURCES = {"assemblee", "senat"}
PORTABLE_COMPONENTS = ("lexicon", "portable_ridge", "portable_lgbm")
PROXY_COMPONENTS = ("embedding", "tfidf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--portable-dir", type=Path, default=Path("outputs/emobank_portable"))
    parser.add_argument(
        "--emobank-dir",
        type=Path,
        default=None,
        help="emobank_proxy output (embedding/TF-IDF components). Omit to blend portable components only.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/targets_v4"))
    parser.add_argument(
        "--components",
        nargs="+",
        default=None,
        help="Subset of components to blend (default: all available).",
    )
    parser.add_argument(
        "--tfidf-french",
        action="store_true",
        help="Use the dictionary-translated TF-IDF prediction on French rows (off: French rows skip TF-IDF).",
    )
    parser.add_argument(
        "--tfidf-bridge-dir",
        type=Path,
        default=None,
        help="tfidf_bridge output: French rows take the bridge prediction as their TF-IDF component.",
    )
    parser.add_argument(
        "--chunk-dir",
        type=Path,
        default=None,
        help="chunk_scores output: chunk-level embedding/TF-IDF scores replace the speech-level ones (Phase 3, v6).",
    )
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=["train", "test"])
    parser.add_argument("--per-language", action="store_true")
    return parser.parse_args()


def load_emobank_components(args: argparse.Namespace) -> pd.DataFrame:
    frame = pd.read_csv(args.portable_dir / "emobank_components.csv")
    if args.emobank_dir is not None:
        proxy = pd.read_csv(args.emobank_dir / "emobank_components.csv")
        keep = ["id"] + [f"{name}_{axis}" for name in PROXY_COMPONENTS for axis in AXES]
        frame = frame.merge(proxy[keep], on="id", how="inner", validate="one_to_one")
    return frame


def available_components(frame: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    names = [name for name in (*PORTABLE_COMPONENTS, *PROXY_COMPONENTS) if f"{name}_valence" in frame]
    if args.components:
        unknown = set(args.components) - set(names)
        if unknown:
            raise ValueError(f"Unavailable components: {sorted(unknown)}")
        names = [name for name in names if name in args.components]
    return names


def fit_blend(frame: pd.DataFrame, names: list[str], axis: str) -> dict[str, object]:
    dev = frame[frame["split"] == "dev"]
    test = frame[frame["split"] == "test"]
    y_dev = dev[axis].to_numpy(dtype=np.float64)
    y_test = test[axis].to_numpy(dtype=np.float64)
    calibration = {
        name: fit_affine_calibration(dev[f"{name}_{axis}"].to_numpy(dtype=np.float64), y_dev) for name in names
    }

    def calibrated(split: pd.DataFrame) -> np.ndarray:
        return np.column_stack(
            [apply_affine(split[f"{name}_{axis}"].to_numpy(dtype=np.float64), *calibration[name], clip=False) for name in names]
        )

    center = float(y_dev.mean())
    weights, _ = nnls(calibrated(dev) - center, y_dev - center)
    if weights.sum() <= 0:
        raise ValueError(f"NNLS returned all-zero weights for {axis}")
    test_blend = center + (calibrated(test) - center) @ weights
    report = {
        "weights": dict(zip(names, map(float, weights))),
        "calibration": {name: {"slope": s, "intercept": i} for name, (s, i) in calibration.items()},
        "center": center,
        "reference": {"mean": center, "std": float(y_dev.std())},
        "emobank_test_ccc": {
            "blend_rescaled": ccc(calibrate_to_reference(test_blend, center, float(y_dev.std())), y_test),
            "blend_pearson": float(np.corrcoef(test_blend, y_test)[0, 1]),
            **{
                name: ccc(apply_affine(test[f"{name}_{axis}"].to_numpy(dtype=np.float64), *calibration[name]), y_test)
                for name in names
            },
        },
    }
    return report


def load_competition(args: argparse.Namespace, split: str) -> pd.DataFrame:
    frame = pd.read_csv(args.portable_dir / f"{split}_pred.csv")
    if args.emobank_dir is not None:
        proxy = pd.read_csv(args.emobank_dir / f"{split}_pred.csv")
        keep = ["id"] + [f"emo_emb_{axis}" for axis in AXES] + [f"emo_tfidf_{axis}" for axis in AXES]
        proxy = proxy[keep].rename(
            columns={
                **{f"emo_emb_{axis}": f"embedding_{axis}" for axis in AXES},
                **{f"emo_tfidf_{axis}": f"tfidf_{axis}" for axis in AXES},
            }
        )
        if args.chunk_dir is not None:
            chunk_path = args.chunk_dir / f"{split}_pred.csv"
            if not chunk_path.exists():
                raise FileNotFoundError(f"--chunk-dir has no {split} scores ({chunk_path}); pass --splits test")
            proxy = pd.read_csv(chunk_path, usecols=keep).rename(
                columns={
                    **{f"emo_emb_{axis}": f"embedding_{axis}" for axis in AXES},
                    **{f"emo_tfidf_{axis}": f"tfidf_{axis}" for axis in AXES},
                }
            )
        frame = frame.merge(proxy, on="id", how="left", validate="one_to_one")
        french = frame["source"].isin(FRENCH_SOURCES)
        if args.tfidf_bridge_dir is not None:
            bridge = pd.read_csv(args.tfidf_bridge_dir / f"{split}_pred.csv")
            bridge = bridge[["id", "bridge_trained_on", *(f"tfidf_bridge_{axis}" for axis in AXES)]]
            frame = frame.merge(bridge, on="id", how="left", validate="one_to_one")
            for axis in AXES:
                frame[f"tfidf_real_{axis}"] = frame[f"tfidf_{axis}"]
                frame.loc[french, f"tfidf_{axis}"] = frame.loc[french, f"tfidf_bridge_{axis}"]
        elif not args.tfidf_french:
            for axis in AXES:
                frame.loc[french, f"tfidf_{axis}"] = np.nan
    return frame


def apply_blend(frame: pd.DataFrame, names: list[str], axis: str, blend: dict[str, object]) -> np.ndarray:
    weights = np.asarray([blend["weights"][name] for name in names])
    center = float(blend["center"])
    values = np.column_stack(
        [
            apply_affine(
                frame[f"{name}_{axis}"].to_numpy(dtype=np.float64),
                blend["calibration"][name]["slope"],
                blend["calibration"][name]["intercept"],
                clip=False,
            )
            for name in names
        ]
    )
    available = np.isfinite(values)
    # Rows missing a component (French TF-IDF) spread its weight over the rest.
    row_weights = np.where(available, weights, 0.0)
    scale = weights.sum() / np.maximum(row_weights.sum(axis=1, keepdims=True), 1e-12)
    return center + np.sum(np.nan_to_num(values - center) * row_weights * scale, axis=1)


def english_rehearsal(frame: pd.DataFrame, names: list[str], blends: dict[str, dict[str, object]]) -> dict[str, object]:
    """Replay the French situation on English rows the bridge never trained on.

    Compares, against the blend built with the real TF-IDF prediction, the blend
    with the bridge in its place (what French rows get with the bridge) and the
    blend without TF-IDF (what French rows get otherwise).
    """
    rows = frame[~frame["source"].isin(FRENCH_SOURCES) & ~frame["bridge_trained_on"].astype(bool)]
    report: dict[str, object] = {"rows": int(len(rows))}
    for axis in AXES:
        variants = {}
        for label, column in (("real", f"tfidf_real_{axis}"), ("bridge", f"tfidf_bridge_{axis}"), ("none", None)):
            variant = rows.copy()
            variant[f"tfidf_{axis}"] = variant[column] if column else np.nan
            variants[label] = apply_blend(variant, names, axis, blends[axis])
        report[axis] = {
            "r_bridge_vs_real": float(np.corrcoef(variants["bridge"], variants["real"])[0, 1]),
            "r_none_vs_real": float(np.corrcoef(variants["none"], variants["real"])[0, 1]),
            "std_ratio_bridge_vs_real": float(variants["bridge"].std() / variants["real"].std()),
            "std_ratio_none_vs_real": float(variants["none"].std() / variants["real"].std()),
        }
    return report


def rescale(values: np.ndarray, sources: np.ndarray, reference: dict[str, float], per_language: bool) -> np.ndarray:
    if per_language:
        values = values.copy()
        french = np.isin(sources, list(FRENCH_SOURCES))
        for mask in (french, ~french):
            if mask.any():
                values[mask] = (values[mask] - values[mask].mean()) / max(values[mask].std(), 1e-12)
    return calibrate_to_reference(values, reference["mean"], reference["std"])


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    emobank = load_emobank_components(args)
    names = available_components(emobank, args)
    blends = {axis: fit_blend(emobank, names, axis) for axis in AXES}
    for axis, blend in blends.items():
        print(
            f"{axis}: weights={ {k: round(v, 3) for k, v in blend['weights'].items()} } "
            f"EmoBank test CCC blend={blend['emobank_test_ccc']['blend_rescaled']:.4f}",
            flush=True,
        )

    if args.tfidf_bridge_dir is not None and args.tfidf_french:
        raise ValueError("--tfidf-bridge-dir and --tfidf-french are mutually exclusive")
    summary: dict[str, object] = {
        "components": names,
        "per_language": args.per_language,
        "tfidf_french": args.tfidf_french,
        "tfidf_bridge": str(args.tfidf_bridge_dir) if args.tfidf_bridge_dir else None,
        "chunk_dir": str(args.chunk_dir) if args.chunk_dir else None,
        "axes": blends,
    }
    for split in args.splits:
        frame = load_competition(args, split)
        if split == "test" and args.tfidf_bridge_dir is not None and "tfidf" in names:
            summary["english_rehearsal"] = english_rehearsal(frame, names, blends)
            print(f"english rehearsal: {json.dumps(summary['english_rehearsal'])}", flush=True)
        output = frame[["id", "source"]].copy()
        for axis, column in zip(AXES, V4_TARGET_COLUMNS):
            raw = apply_blend(frame, names, axis, blends[axis])
            output[f"{column}_raw"] = raw
            output[column] = rescale(raw, frame["source"].to_numpy(), blends[axis]["reference"], args.per_language)
        output.to_csv(args.output_dir / f"{split}_targets.csv", index=False)
        stats = output.groupby("source")[list(V4_TARGET_COLUMNS)].agg(["mean", "std"]).round(4)
        summary[f"{split}_by_source"] = {
            str(source): {f"{column}_{stat}": float(value) for (column, stat), value in row.items()}
            for source, row in stats.iterrows()
        }
        print(f"{split}:\n{stats}", flush=True)
        if split == "test":
            submission = output[["id", *V4_TARGET_COLUMNS]].rename(columns=dict(zip(V4_TARGET_COLUMNS, SUBMISSION_TARGETS)))
            submission.to_csv(args.output_dir / "submission_direct.csv", index=False)
    (args.output_dir / "blend_report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"wrote {args.output_dir}/submission_direct.csv", flush=True)


if __name__ == "__main__":
    main()
