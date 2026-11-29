"""Blend of EmoBank components with weights fitted on human labels (the submitted arousal).

Five components per axis:
- the NRC lexicon mean, portable Ridge and portable LightGBM (``portable_models``);
- the embedding and TF-IDF Ridge (``emobank_proxy``), scored per sentence
  (``chunk_scores``). French speeches take the TF-IDF component from ``tfidf_bridge``.

Each component is first affinely calibrated to the EmoBank label scale on the
dev split. Non-negative weights are then fitted on EmoBank dev against the human
labels (NNLS around the dev mean) and checked on EmoBank test, which nothing was
fitted on. The blended test values are rescaled to the EmoBank dev mean/std.

This is the v6 configuration. Its arousal is the submitted arousal, and its
valence feeds the ParlaSent stack's report.

Stage ``blend`` writes ``test_targets.csv`` (``proxy_{axis}_v4_raw`` and the
rescaled ``proxy_{axis}_v4``; the column names date from v4) and ``blend_report.json``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from hickathon_team37.config import PipelineConfig
from hickathon_team37.data import AXES, FRENCH_SOURCES
from hickathon_team37.metrics import apply_affine, calibrate_to_reference, ccc, fit_affine_calibration

COMPONENTS = ("lexicon", "portable_ridge", "portable_lgbm", "embedding", "tfidf")
PROXY_COMPONENTS = ("embedding", "tfidf")
TARGET_COLUMNS = {"valence": "proxy_valence_v4", "arousal": "proxy_arousal_v4"}
PROXY_RENAME = {
    **{f"emo_emb_{axis}": f"embedding_{axis}" for axis in AXES},
    **{f"emo_tfidf_{axis}": f"tfidf_{axis}" for axis in AXES},
}


# --------------------------------------------------------------------------- fitting and applying


def fit_blend(frame: pd.DataFrame, names: list[str], axis: str) -> dict[str, object]:
    """Calibrate each component on EmoBank dev, fit NNLS weights on dev, score on test."""
    dev = frame[frame["split"] == "dev"]
    test = frame[frame["split"] == "test"]
    y_dev = dev[axis].to_numpy(dtype=np.float64)
    y_test = test[axis].to_numpy(dtype=np.float64)
    calibration = {name: fit_affine_calibration(dev[f"{name}_{axis}"].to_numpy(dtype=np.float64), y_dev) for name in names}

    def calibrated(split: pd.DataFrame) -> np.ndarray:
        return np.column_stack(
            [apply_affine(split[f"{name}_{axis}"].to_numpy(dtype=np.float64), *calibration[name], clip=False) for name in names]
        )

    center = float(y_dev.mean())
    weights, _ = nnls(calibrated(dev) - center, y_dev - center)
    if weights.sum() <= 0:
        raise ValueError(f"NNLS returned all-zero weights for {axis}")
    test_blend = center + (calibrated(test) - center) @ weights
    return {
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


def apply_blend(frame: pd.DataFrame, names: list[str], axis: str, blend: dict[str, object]) -> np.ndarray:
    """Blend the ``{name}_{axis}`` columns of ``frame``. Rows missing a component spread its weight over the rest."""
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
    row_weights = np.where(available, weights, 0.0)
    scale = weights.sum() / np.maximum(row_weights.sum(axis=1, keepdims=True), 1e-12)
    return center + np.sum(np.nan_to_num(values - center) * row_weights * scale, axis=1)


def english_rehearsal(frame: pd.DataFrame, names: list[str], blends: dict[str, dict[str, object]]) -> dict[str, object]:
    """Replay the French situation on English rows the bridge never trained on.

    Against the blend built with the real TF-IDF prediction, compares the blend
    with the bridge in its place (what French rows get) and the blend without
    TF-IDF (what French rows would get without the bridge).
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


# --------------------------------------------------------------------------- inputs


def load_emobank_components(cfg: PipelineConfig) -> pd.DataFrame:
    """EmoBank dev/test predictions of every component, with the human labels."""
    frame = pd.read_csv(cfg.stage_dir("portable_models") / "emobank_components.csv")
    proxy = pd.read_csv(cfg.stage_dir("emobank_proxy") / "emobank_components.csv")
    keep = ["id"] + [f"{name}_{axis}" for name in PROXY_COMPONENTS for axis in AXES]
    return frame.merge(proxy[keep], on="id", how="inner", validate="one_to_one")


def load_test_components(cfg: PipelineConfig) -> pd.DataFrame:
    """Every component on the test speeches. French TF-IDF is the bridge's; the real one is kept as ``tfidf_real_*``."""
    frame = pd.read_csv(cfg.stage_dir("portable_models") / "test_pred.csv")
    keep = ["id", *PROXY_RENAME]
    chunks = pd.read_csv(cfg.stage_dir("chunk_scores") / "test_pred.csv", usecols=keep).rename(columns=PROXY_RENAME)
    frame = frame.merge(chunks, on="id", how="left", validate="one_to_one")
    bridge = pd.read_csv(cfg.stage_dir("tfidf_bridge") / "test_pred.csv")
    bridge = bridge[["id", "bridge_trained_on", *(f"tfidf_bridge_{axis}" for axis in AXES)]]
    frame = frame.merge(bridge, on="id", how="left", validate="one_to_one")
    french = frame["source"].isin(FRENCH_SOURCES)
    for axis in AXES:
        frame[f"tfidf_real_{axis}"] = frame[f"tfidf_{axis}"]
        frame.loc[french, f"tfidf_{axis}"] = frame.loc[french, f"tfidf_bridge_{axis}"]
    return frame


# --------------------------------------------------------------------------- stage


def run(cfg: PipelineConfig) -> None:
    """Stage ``blend``."""
    output_dir = cfg.stage_dir("blend")
    names = list(COMPONENTS)
    emobank = load_emobank_components(cfg)
    blends = {axis: fit_blend(emobank, names, axis) for axis in AXES}
    for axis, blend in blends.items():
        print(
            f"  {axis}: weights={ {k: round(v, 3) for k, v in blend['weights'].items()} } "
            f"EmoBank test CCC={blend['emobank_test_ccc']['blend_rescaled']:.4f}",
            flush=True,
        )

    frame = load_test_components(cfg)
    report: dict[str, object] = {"components": names, "axes": blends, "english_rehearsal": english_rehearsal(frame, names, blends)}
    output = frame[["id", "source"]].copy()
    for axis, column in TARGET_COLUMNS.items():
        raw = apply_blend(frame, names, axis, blends[axis])
        output[f"{column}_raw"] = raw
        output[column] = calibrate_to_reference(raw, blends[axis]["reference"]["mean"], blends[axis]["reference"]["std"])
    output.to_csv(output_dir / "test_targets.csv", index=False)
    stats = output.groupby("source")[list(TARGET_COLUMNS.values())].agg(["mean", "std"])
    report["test_by_source"] = {
        str(source): {f"{column}_{stat}": float(value) for (column, stat), value in row.items()} for source, row in stats.iterrows()
    }
    (output_dir / "blend_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
