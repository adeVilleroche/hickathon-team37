"""EmoBank valence/arousal regressors on the organizers' English-space features.

Training uses NRC/context features recomputed on EmoBank sentences
(``portable_features``); prediction uses the columns shipped in the
competition CSVs, which the organizers computed on the English translation of
every speech. French and English rows therefore go through the same model and
the same lexicon scale.

Outputs (``--output-dir``):
- ``emobank_components.csv``: dev/test predictions of every component on
  EmoBank with human labels, used by ``hybrid_targets`` to fit blend weights
  and by ``compare_regressor`` as the reference set.
- ``{train,test}_pred.csv``: competition predictions (raw and dev-calibrated).
- ``metrics.json``, ``features.json``, models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hickathon_team37.emobank_proxy import load_emobank
from hickathon_team37.metrics import apply_affine, ccc, fit_affine_calibration, regression_metrics
from hickathon_team37.portable_features import (
    TRANSFER_COLUMNS,
    compute_frame,
    fidelity,
    load_lexicon,
    set_lexicon,
)

AXES = (("valence", "V"), ("arousal", "A"))
MODELS = ("ridge", "lgbm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--lexicon-dir", type=Path, default=Path("data/lexicons"))
    parser.add_argument("--emobank-path", type=Path, default=Path("data/emobank/emobank.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/emobank_portable"))
    parser.add_argument(
        "--min-fidelity",
        type=float,
        default=0.85,
        help="Keep features whose recomputation correlates with the shipped column at least this much.",
    )
    parser.add_argument("--fidelity-rows", type=int, default=5000)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def select_features(args: argparse.Namespace) -> tuple[list[str], pd.DataFrame]:
    report = fidelity(args.data_dir, args.fidelity_rows, args.seed)
    keep = report[(report["column"].isin(TRANSFER_COLUMNS)) & (report["corr"] >= args.min_fidelity)]
    return keep["column"].tolist(), report


def build_models(seed: int, ridge_alpha: float) -> dict[str, object]:
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha)),
        "lgbm": lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            verbose=-1,
        ),
    }


def lexicon_column(axis_code: str) -> str:
    return f"nrc_{axis_code}_mean"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_lexicon(load_lexicon(args.lexicon_dir))

    features, report = select_features(args)
    report.to_csv(args.output_dir / "fidelity.csv", index=False)
    print(f"portable features kept={len(features)} (min fidelity {args.min_fidelity})", flush=True)

    emobank = load_emobank(args.emobank_path)
    emobank_features = compute_frame(emobank["text"])
    splits = {name: emobank["split"].to_numpy() == name for name in ("train", "dev", "test")}

    components = pd.DataFrame(
        {"id": emobank["id"], "split": emobank["split"], "valence": emobank["valence"], "arousal": emobank["arousal"]}
    )
    fitted: dict[str, dict[str, object]] = {}
    calibration: dict[str, dict[str, dict[str, float]]] = {}
    metrics: dict[str, object] = {}
    X = emobank_features[features].to_numpy(dtype=np.float64)

    for axis, code in AXES:
        y = emobank[axis].to_numpy(dtype=np.float64)
        fitted[axis] = {}
        calibration[axis] = {}
        metrics[axis] = {}
        candidates = {"lexicon": emobank_features[lexicon_column(code)].to_numpy(dtype=np.float64)}
        for name, model in build_models(args.seed, args.ridge_alpha).items():
            model.fit(X[splits["train"]], y[splits["train"]])
            fitted[axis][name] = model
            candidates[f"portable_{name}"] = model.predict(X)
        for name, prediction in candidates.items():
            slope, intercept = fit_affine_calibration(prediction[splits["dev"]], y[splits["dev"]])
            calibration[axis][name] = {"slope": slope, "intercept": intercept}
            components[f"{name}_{axis}"] = prediction
            metrics[axis][name] = {
                split: {
                    "raw": regression_metrics(prediction[mask], y[mask]),
                    "calibrated_ccc": ccc(apply_affine(prediction[mask], slope, intercept), y[mask]),
                }
                for split, mask in (("dev", splits["dev"]), ("test", splits["test"]))
            }
            print(
                f"{axis:8s} {name:15s} dev ccc={metrics[axis][name]['dev']['calibrated_ccc']:.4f} "
                f"test ccc={metrics[axis][name]['test']['calibrated_ccc']:.4f} "
                f"test r={np.corrcoef(prediction[splits['test']], y[splits['test']])[0, 1]:.4f}",
                flush=True,
            )

    components[components["split"] != "train"].to_csv(args.output_dir / "emobank_components.csv", index=False)
    emobank_features.assign(id=emobank["id"], split=emobank["split"]).to_csv(
        args.output_dir / "emobank_features.csv", index=False
    )
    joblib.dump(fitted, args.output_dir / "models.joblib")
    for name, payload in (
        ("metrics.json", metrics),
        ("calibration.json", calibration),
        ("features.json", {"features": features, "min_fidelity": args.min_fidelity}),
    ):
        (args.output_dir / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for split, filename in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
        usecols = sorted({"id", "source", *features, "nrc_V_mean", "nrc_A_mean"})
        frame = pd.read_csv(args.data_dir / filename, usecols=usecols, nrows=args.max_rows)
        X_competition = frame[features].to_numpy(dtype=np.float64)
        output = pd.DataFrame({"id": frame["id"], "source": frame["source"]})
        for axis, code in AXES:
            raw = {"lexicon": frame[lexicon_column(code)].to_numpy(dtype=np.float64)}
            for name, model in fitted[axis].items():
                raw[f"portable_{name}"] = model.predict(X_competition)
            for name, prediction in raw.items():
                cal = calibration[axis][name]
                output[f"{name}_{axis}"] = prediction
                output[f"{name}_{axis}_cal"] = apply_affine(prediction, cal["slope"], cal["intercept"])
        output.to_csv(args.output_dir / f"{split}_pred.csv", index=False)
        summary = output.groupby("source")[
            [f"portable_lgbm_{axis}_cal" for axis, _ in AXES]
        ].agg(["mean", "std"])
        print(f"wrote {split}_pred.csv rows={len(output)}\n{summary.round(4)}", flush=True)


if __name__ == "__main__":
    main()
