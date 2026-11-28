"""Is a regressor on top of the pseudo-targets worth it?

Two checks, neither spends a leaderboard submission:

1. Legacy: how different the 0.55 submission (XGBoost on v3 targets) was from
   the v3 pseudo-target it was trained on (both saved in its predictions file;
   ``outputs/targets_v3`` was regenerated afterwards and no longer matches). If they are nearly identical the
   regressor contributed nothing on the leaderboard.
2. Human labels: train a student regressor on competition rows to predict the
   v4 pseudo-target from the portable organizer features, then score it on
   EmoBank test (human labels, features recomputed with ``portable_features``)
   against the direct v4 blend. A student can only beat its teacher by
   denoising it; this measures whether it does.

Caveat for (2): the direct blend's components were trained on EmoBank train,
so EmoBank test is in-domain for them and out-of-domain for the student.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from hickathon_team37.blend_targets import AXES, V4_TARGET_COLUMNS, apply_blend, load_emobank_components
from hickathon_team37.metrics import apply_affine, ccc, fit_affine_calibration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--portable-dir", type=Path, default=Path("outputs/emobank_portable"))
    parser.add_argument("--emobank-dir", type=Path, default=None)
    parser.add_argument("--targets-dir", type=Path, default=Path("outputs/targets_v4"))
    parser.add_argument(
        "--legacy-predictions",
        type=Path,
        default=Path("outputs/baseline_055/honest_predictions.csv"),
        help="predictions.csv of the 0.55 run: model output next to the exact pseudo-target it was trained on.",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/regressor_comparison.json"))
    parser.add_argument("--sample-rows", type=int, default=300_000)
    parser.add_argument("--max-rounds", type=int, default=800)
    parser.add_argument("--nthread", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def legacy_check(args: argparse.Namespace) -> dict[str, float] | None:
    if not args.legacy_predictions.exists():
        return None
    merged = pd.read_csv(args.legacy_predictions)
    result = {}
    for axis in AXES:
        model = merged[f"model_{axis}"].to_numpy()
        proxy = merged[f"direct_target_{axis}"].to_numpy()
        result[f"{axis}_pearson"] = float(np.corrcoef(model, proxy)[0, 1])
        result[f"{axis}_ccc"] = ccc(model, proxy)
    return result


def group_split(frame: pd.DataFrame, seed: int, fraction: float = 0.1) -> np.ndarray:
    groups = (frame["source"].astype(str) + "_" + frame["date"].astype(str)).to_numpy()
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    held_out = set(rng.choice(unique, size=max(1, int(len(unique) * fraction)), replace=False))
    return np.isin(groups, list(held_out))


def main() -> None:
    args = parse_args()
    report: dict[str, object] = {"legacy_v3_regressor_vs_proxy_on_test": legacy_check(args)}
    print(f"legacy: {report['legacy_v3_regressor_vs_proxy_on_test']}", flush=True)

    features = json.loads((args.portable_dir / "features.json").read_text())["features"]
    blend_report = json.loads((args.targets_dir / "blend_report.json").read_text())
    names = blend_report["components"]

    train = pd.read_csv(args.data_dir / "x_train_final.csv", usecols=["id", "source", "date", *features])
    targets = pd.read_csv(args.targets_dir / "train_targets.csv", usecols=["id", *V4_TARGET_COLUMNS])
    train = train.merge(targets, on="id", validate="one_to_one")
    if args.sample_rows and len(train) > args.sample_rows:
        train = train.sample(n=args.sample_rows, random_state=args.seed).reset_index(drop=True)
    held_out = group_split(train, args.seed)

    emobank_features = pd.read_csv(args.portable_dir / "emobank_features.csv")
    emobank = load_emobank_components(argparse.Namespace(portable_dir=args.portable_dir, emobank_dir=args.emobank_dir))
    emobank = emobank.merge(emobank_features[["id", *features]], on="id", validate="one_to_one")
    dev = emobank[emobank["split"] == "dev"].reset_index(drop=True)
    test = emobank[emobank["split"] == "test"].reset_index(drop=True)

    report["axes"] = {}
    for axis, target in zip(AXES, V4_TARGET_COLUMNS):
        X = train[features].to_numpy(dtype=np.float32)
        y = train[target].to_numpy(dtype=np.float32)
        dtrain = xgb.DMatrix(X[~held_out], label=y[~held_out])
        dval = xgb.DMatrix(X[held_out], label=y[held_out])
        booster = xgb.train(
            {
                "objective": "reg:squarederror",
                "eta": 0.05,
                "max_depth": 6,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 20,
                "tree_method": "hist",
                "nthread": args.nthread,
                "seed": args.seed,
            },
            dtrain,
            num_boost_round=args.max_rounds,
            evals=[(dval, "val")],
            early_stopping_rounds=50,
            verbose_eval=False,
        )
        rounds = (0, booster.best_iteration + 1)
        in_domain = booster.predict(dval, iteration_range=rounds)

        def student(split: pd.DataFrame) -> np.ndarray:
            return booster.predict(xgb.DMatrix(split[features].to_numpy(dtype=np.float32)), iteration_range=rounds)

        y_dev = dev[axis].to_numpy()
        y_test = test[axis].to_numpy()
        student_dev, student_test = student(dev), student(test)
        direct_dev = apply_blend(dev, names, axis, blend_report["axes"][axis])
        direct_test = apply_blend(test, names, axis, blend_report["axes"][axis])

        def calibrated_ccc(dev_pred: np.ndarray, test_pred: np.ndarray) -> float:
            return ccc(apply_affine(test_pred, *fit_affine_calibration(dev_pred, y_dev)), y_test)

        rows = {
            "direct_v4": calibrated_ccc(direct_dev, direct_test),
            "student": calibrated_ccc(student_dev, student_test),
        }
        for weight in (0.25, 0.5, 0.75):
            mix_dev = weight * student_dev + (1 - weight) * direct_dev
            mix_test = weight * student_test + (1 - weight) * direct_test
            rows[f"mix_student_{weight}"] = calibrated_ccc(mix_dev, mix_test)
        report["axes"][axis] = {
            "emobank_test_ccc": rows,
            "student_vs_teacher_in_domain": {
                "ccc": ccc(in_domain, y[held_out]),
                "pearson": float(np.corrcoef(in_domain, y[held_out])[0, 1]),
            },
            "student_vs_teacher_on_emobank_test_pearson": float(np.corrcoef(student_test, direct_test)[0, 1]),
            "best_iteration": int(booster.best_iteration),
        }
        print(f"{axis}: {json.dumps(report['axes'][axis], indent=1)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
