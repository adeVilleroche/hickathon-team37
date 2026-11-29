"""EmoBank valence/arousal models on the organizers' English-space NRC features.

The competition CSVs ship NRC/context features that the organizers computed on
an English translation of every speech, French included. ``features.portable``
recomputes the same formulas on EmoBank sentences, so models trained on
EmoBank's human labels can be applied to French and English speeches alike,
through the shipped columns. Only features that are faithful (fidelity r >=
``MIN_FIDELITY``) and length-independent are used.

Components per axis: ``lexicon`` (the NRC mean itself), ``portable_ridge`` and
``portable_lgbm``.

Stage ``portable_models`` writes ``fidelity.csv``, ``features.json``,
``models.joblib``, ``calibration.json``, ``metrics.json``,
``emobank_components.csv`` (dev/test predictions with labels, for the blend) and
``{train,test}_pred.csv`` (competition predictions, raw and dev-calibrated).
"""

from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hickathon_team37.config import PipelineConfig
from hickathon_team37.data import competition_path, load_columns, load_emobank
from hickathon_team37.features.portable import TRANSFER_COLUMNS, compute_frame, fidelity, load_lexicon, set_lexicon
from hickathon_team37.metrics import apply_affine, ccc, fit_affine_calibration, regression_metrics

AXES = (("valence", "V"), ("arousal", "A"))
MIN_FIDELITY = 0.85  # keep features whose recomputation correlates at least this much with the shipped column
FIDELITY_ROWS = 5000  # English test rows used to measure fidelity
RIDGE_ALPHA = 10.0


def select_features(cfg: PipelineConfig) -> tuple[list[str], pd.DataFrame]:
    report = fidelity(competition_path(cfg, "test"), FIDELITY_ROWS, cfg.seed)
    keep = report[(report["column"].isin(TRANSFER_COLUMNS)) & (report["corr"] >= MIN_FIDELITY)]
    return keep["column"].tolist(), report


def build_models(seed: int) -> dict[str, object]:
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA)),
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


def run(cfg: PipelineConfig) -> None:
    """Stage ``portable_models``: fit on EmoBank, calibrate on dev, predict the test speeches."""
    output_dir = cfg.stage_dir("portable_models")
    set_lexicon(load_lexicon(cfg.lexicon_dir))
    features, report = select_features(cfg)
    report.to_csv(output_dir / "fidelity.csv", index=False)
    print(f"  portable features kept={len(features)} (min fidelity {MIN_FIDELITY})", flush=True)

    emobank = load_emobank(cfg.emobank_path)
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
        fitted[axis], calibration[axis], metrics[axis] = {}, {}, {}
        candidates = {"lexicon": emobank_features[lexicon_column(code)].to_numpy(dtype=np.float64)}
        for name, model in build_models(cfg.seed).items():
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
                f"  {axis:8s} {name:15s} EmoBank dev CCC={metrics[axis][name]['dev']['calibrated_ccc']:.4f} "
                f"test CCC={metrics[axis][name]['test']['calibrated_ccc']:.4f}",
                flush=True,
            )

    components[components["split"] != "train"].to_csv(output_dir / "emobank_components.csv", index=False)
    joblib.dump(fitted, output_dir / "models.joblib")
    for name, payload in (
        ("metrics.json", metrics),
        ("calibration.json", calibration),
        ("features.json", {"features": features, "min_fidelity": MIN_FIDELITY}),
    ):
        (output_dir / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Train predictions are not used by v8; Part 2 (part2/build_dataset.py) reads them.
    for split in ("train", "test"):
        frame = load_columns(cfg, split, sorted({"id", "source", *features, "nrc_V_mean", "nrc_A_mean"}))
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
        output.to_csv(output_dir / f"{split}_pred.csv", index=False)
        print(f"  wrote {split}_pred.csv rows={len(output)}", flush=True)
