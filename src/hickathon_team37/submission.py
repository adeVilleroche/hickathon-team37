"""The submitted file (v8): ParlaSent-weighted valence and blend arousal.

- Valence: ``parlasent`` (v8), leaderboard 0.57.
- Arousal: the ``blend`` of EmoBank components scored per sentence (v6),
  leaderboard 0.51.

Both columns are rescaled to the EmoBank dev mean/std, the calibration used
since v3. Leaderboard scores were used only to choose between whole versions.

Stage ``submission`` writes ``submission.csv`` in the ``y_test_zero.csv`` format
and ``final_report.json`` (per-source mean/std).
"""

from __future__ import annotations

import json

import pandas as pd

from hickathon_team37.config import PipelineConfig
from hickathon_team37.data import load_columns, load_template
from hickathon_team37.metrics import calibrate_to_reference

SUBMISSION_COLUMNS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}


def aligned_column(path, column: str, ids) -> pd.Series:
    """``column`` of a stage output, in ``ids`` order; fails if an id is missing."""
    values = pd.read_csv(path, usecols=["id", column]).set_index("id").reindex(ids)[column]
    if values.isna().any():
        raise ValueError(f"{path} does not cover every test id")
    return values


def build_submission(cfg: PipelineConfig) -> pd.DataFrame:
    template = load_template(cfg)
    ids = template["id"].to_numpy()
    reference = json.loads((cfg.stage_dir("emobank_proxy") / "calibration.json").read_text(encoding="utf-8"))["reference"]
    valence = aligned_column(cfg.stage_dir("parlasent") / "test_targets.csv", "proxy_valence_v8", ids)
    arousal = aligned_column(cfg.stage_dir("blend") / "test_targets.csv", "proxy_arousal_v4", ids)
    submission = pd.DataFrame({"id": ids})
    for axis, values in (("valence", valence), ("arousal", arousal)):
        stats = reference[axis]
        submission[SUBMISSION_COLUMNS[axis]] = calibrate_to_reference(values.to_numpy(), stats["mean"], stats["std"])
    if list(submission.columns) != list(template.columns) or submission.isna().any(axis=None):
        raise ValueError("submission does not match the y_test_zero.csv format")
    return submission


def run(cfg: PipelineConfig) -> None:
    """Stage ``submission``."""
    output_dir = cfg.stage_dir("submission")
    submission = build_submission(cfg)
    submission.to_csv(output_dir / "submission.csv", index=False)
    sources = load_columns(cfg, "test", ["id", "source"]).set_index("id").reindex(submission["id"])["source"].to_numpy()
    by_source = submission.drop(columns="id").groupby(sources).agg(["mean", "std"])
    report = {
        "rows": len(submission),
        "by_source": {
            str(source): {f"{column}_{stat}": float(value) for (column, stat), value in row.items()}
            for source, row in by_source.iterrows()
        },
    }
    (output_dir / "final_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  per-source mean/std:\n{by_source.round(4)}", flush=True)
