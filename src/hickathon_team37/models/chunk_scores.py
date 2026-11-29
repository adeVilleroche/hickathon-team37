"""EmoBank proxy models applied sentence by sentence, then averaged per speech.

The target is named "chunks weighted mean", and the EmoBank models were trained
on single sentences, yet ``emobank_proxy`` scores whole speeches. Here each test
speech is split into sentences, every sentence is scored with the EmoBank
embedding and TF-IDF models, and the scores are averaged per speech, weighted by
word count. Speeches with no scorable sentence keep their speech-level prediction.

Stage ``chunk_scores`` writes ``test_pred.csv`` with the same raw columns as
``emobank_proxy`` (``emo_emb_*``, ``emo_tfidf_*``) plus ``chunk_words``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hickathon_team37.config import PipelineConfig
from hickathon_team37.data import AXES, build_french_to_english, is_french, load_columns
from hickathon_team37.metrics import pearson
from hickathon_team37.models.embeddings import AlignedEmbeddings
from hickathon_team37.models.emobank_proxy import EmoBankProxy
from hickathon_team37.text import explode_sentences, weighted_by_row

SCORE_COLUMNS = [f"emo_{model}_{axis}" for model in ("emb", "tfidf") for axis in AXES]
BATCH_SENTENCES = 250_000  # bounds memory on the full test split


def run(cfg: PipelineConfig) -> None:
    """Stage ``chunk_scores``."""
    output_dir = cfg.stage_dir("chunk_scores")
    frame = load_columns(cfg, "test", ["id", "source", "clean_text"])
    sentences = explode_sentences(frame)
    print(f"  speeches={len(frame)} sentences={len(sentences)}", flush=True)

    embeddings = AlignedEmbeddings.load(cfg.stage_dir("embeddings"))
    proxy = EmoBankProxy.load(cfg.stage_dir("emobank_proxy"))
    french_to_english = build_french_to_english(cfg.lexicon_dir)
    parts = []
    for start in range(0, len(sentences), BATCH_SENTENCES):
        batch = sentences.iloc[start : start + BATCH_SENTENCES]
        parts.append(proxy.predict(batch.assign(id=batch["row"]), embeddings, french_to_english)[SCORE_COLUMNS])
    scores = pd.concat(parts, ignore_index=True)

    chunked = weighted_by_row(sentences.reset_index(drop=True), scores, len(frame))
    speech_level = (
        pd.read_csv(cfg.stage_dir("emobank_proxy") / "test_pred.csv", usecols=["id", *SCORE_COLUMNS])
        .set_index("id")
        .reindex(frame["id"])
        .reset_index(drop=True)
    )
    fallback = chunked[SCORE_COLUMNS].isna()
    output = chunked[SCORE_COLUMNS].where(~fallback, speech_level)
    output.insert(0, "id", frame["id"].to_numpy())
    output.insert(1, "source", frame["source"].to_numpy())
    output["chunk_words"] = chunked["chunk_words"]
    output.to_csv(output_dir / "test_pred.csv", index=False)

    english = ~is_french(frame["source"])
    agreement = {column: round(pearson(output[column].to_numpy()[english], speech_level[column].to_numpy()[english]), 4) for column in SCORE_COLUMNS}
    print(f"  speech-level fallbacks: {fallback.sum().to_dict()}", flush=True)
    print(f"  r(sentence-level, speech-level) on English rows: {agreement}", flush=True)
