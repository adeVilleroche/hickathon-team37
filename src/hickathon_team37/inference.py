"""Inference from the full run's checkpoint, with no training.

Loads what ``run_pipeline.py`` saved in ``outputs/full`` and scores new rows:
- the aligned Word2Vec models and the EmoBank embedding/TF-IDF Ridge models
  (``embeddings``, ``emobank_proxy``), applied per sentence and averaged per
  speech by word count, as in ``chunk_scores``;
- the portable Ridge/LightGBM models and the NRC lexicon mean on the shipped
  NRC columns (``portable_models``);
- the blend weights and calibrations fitted on EmoBank dev (``blend``), and the
  EmoBank reference mean/std for the final rescaling (``submission``).

Both axes use the blend. This is exactly the submitted arousal. Valence in the
submission comes from the ParlaSent stack, whose fitted parts were not saved, so
here valence is the blend's valence (the v6 configuration).

French rows get no TF-IDF component: the French TF-IDF bridge is fitted on the
English rows of the run and was not saved. The blend spreads that component's
weight over the other four (``blend.apply_blend``). The English rehearsal of the
full run measures this variant at r = 0.90 against the blend with the real
TF-IDF component.

Rows of another language (for example ``x_Italia.csv``, which has no ``source``)
keep only the three components on the shipped NRC columns: the Word2Vec and
TF-IDF models only read French and English.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hickathon_team37.data import AXES, FRENCH_SOURCES, SOURCE_LANGUAGE, build_french_to_english
from hickathon_team37.metrics import calibrate_to_reference
from hickathon_team37.models.blend import COMPONENTS, PROXY_RENAME, apply_blend
from hickathon_team37.models.chunk_scores import SCORE_COLUMNS
from hickathon_team37.models.embeddings import AlignedEmbeddings
from hickathon_team37.models.emobank_proxy import EmoBankProxy
from hickathon_team37.models.portable_models import AXES as PORTABLE_AXES
from hickathon_team37.models.portable_models import lexicon_column
from hickathon_team37.submission import SUBMISSION_COLUMNS
from hickathon_team37.text import explode_sentences, weighted_by_row


class Checkpoint:
    """The fitted models and parameters of a finished run (``outputs/full`` by default)."""

    def __init__(self, run_dir: Path, lexicon_dir: Path) -> None:
        self.embeddings = AlignedEmbeddings.load(run_dir / "embeddings")
        self.proxy = EmoBankProxy.load(run_dir / "emobank_proxy")
        self.portable = joblib.load(run_dir / "portable_models" / "models.joblib")
        self.portable_features = json.loads((run_dir / "portable_models" / "features.json").read_text())["features"]
        self.blends = json.loads((run_dir / "blend" / "blend_report.json").read_text())["axes"]
        self.reference = json.loads((run_dir / "emobank_proxy" / "calibration.json").read_text())["reference"]
        self.french_to_english = build_french_to_english(lexicon_dir)

    @property
    def required_columns(self) -> list[str]:
        return sorted({"id", "source", "clean_text", *self.portable_features, "nrc_V_mean", "nrc_A_mean"})

    def components(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Raw ``{component}_{axis}`` columns of every row, as ``blend`` reads them."""
        frame = frame.reset_index(drop=True)
        if "id" not in frame:
            frame = frame.assign(id=np.arange(len(frame)))
        if "source" not in frame:
            frame = frame.assign(source="unknown")
        output = pd.DataFrame({"id": frame["id"].to_numpy(), "source": frame["source"].to_numpy()})

        X = frame[self.portable_features].to_numpy(dtype=np.float64)
        for axis, code in PORTABLE_AXES:
            output[f"lexicon_{axis}"] = frame[lexicon_column(code)].to_numpy(dtype=np.float64)
            for name, model in self.portable[axis].items():
                output[f"portable_{name}_{axis}"] = model.predict(X)

        texts = frame[["id", "source", "clean_text"]]
        sentences = explode_sentences(texts).reset_index(drop=True)
        scores = self.proxy.predict(sentences.assign(id=sentences["row"]), self.embeddings, self.french_to_english)[SCORE_COLUMNS]
        chunked = weighted_by_row(sentences, scores, len(frame))[SCORE_COLUMNS]
        speech_level = self.proxy.predict(texts, self.embeddings, self.french_to_english)[SCORE_COLUMNS]
        chunked = chunked.where(chunked.notna(), speech_level).rename(columns=PROXY_RENAME)
        output = pd.concat([output, chunked], axis=1)

        french = output["source"].isin(FRENCH_SOURCES)
        other_language = ~output["source"].isin(SOURCE_LANGUAGE)
        for axis in AXES:
            output.loc[french | other_language, f"tfidf_{axis}"] = np.nan
            output.loc[other_language, f"embedding_{axis}"] = np.nan
        return output

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """``id`` plus the two target columns of ``y_test_zero.csv``."""
        components = self.components(frame)
        result = pd.DataFrame({"id": components["id"]})
        for axis in AXES:
            blend = self.blends[axis]
            raw = apply_blend(components, list(COMPONENTS), axis, blend)
            blended = calibrate_to_reference(raw, blend["reference"]["mean"], blend["reference"]["std"])
            stats = self.reference[axis]
            result[SUBMISSION_COLUMNS[axis]] = calibrate_to_reference(blended, stats["mean"], stats["std"])
        return result
