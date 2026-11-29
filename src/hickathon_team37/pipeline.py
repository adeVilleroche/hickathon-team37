"""The v8 pipeline as an ordered list of cached stages.

Each stage is a function ``run(cfg)`` that reads the outputs of its upstream
stages and writes its own into ``cfg.stage_dir(name)``. Once it succeeds, the
stage writes a ``.stage.json`` marker. On a later run it is skipped if:
- its marker matches the current configuration,
- no upstream stage reran, and
- it was not named in ``force``.

Stages and the stages they read from (see :data:`STAGES`)::

    sample            (sample runs only)
    embeddings        <- sample
    emobank_proxy     <- embeddings
    tfidf_bridge      <- emobank_proxy
    portable_models   <- sample
    sentence_lexicon  <- sample
    chunk_scores      <- embeddings, emobank_proxy
    blend             <- portable_models, emobank_proxy, chunk_scores, tfidf_bridge   (arousal)
    teacher           <- embeddings, emobank_proxy
    parlasent         <- embeddings, emobank_proxy, portable_models, sentence_lexicon,
                         blend, teacher                                               (valence)
    submission        <- parlasent, blend
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Callable, Iterable

from hickathon_team37 import data, submission
from hickathon_team37.config import PipelineConfig
from hickathon_team37.features import lexicon
from hickathon_team37.models import blend, chunk_scores, embeddings, emobank_proxy, parlasent, portable_models, teacher, tfidf_bridge


@dataclass(frozen=True)
class Stage:
    name: str
    run: Callable[[PipelineConfig], None]
    upstream: tuple[str, ...]
    description: str


def run_sample(cfg: PipelineConfig) -> None:
    """Stage ``sample``: write the first ``n_rows // 4`` rows per source of the competition CSVs (sample runs only)."""
    data.write_sample(cfg, cfg.stage_dir("sample"))


STAGES: tuple[Stage, ...] = (
    Stage("sample", run_sample, (), "first rows of each source of the competition CSVs (--n-rows only)"),
    Stage("embeddings", embeddings.run, ("sample",), "Word2Vec per language + Procrustes alignment"),
    Stage("emobank_proxy", emobank_proxy.run, ("embeddings",), "EmoBank TF-IDF and embedding Ridge, speech level"),
    Stage("tfidf_bridge", tfidf_bridge.run, ("emobank_proxy",), "French TF-IDF component from translation-side features"),
    Stage("portable_models", portable_models.run, ("sample",), "EmoBank models on organizer-style NRC features"),
    Stage("sentence_lexicon", lexicon.run, ("sample",), "native-language, negation-aware sentence lexicon"),
    Stage("chunk_scores", chunk_scores.run, ("embeddings", "emobank_proxy"), "EmoBank proxy models per sentence"),
    Stage("blend", blend.run, ("portable_models", "emobank_proxy", "chunk_scores", "tfidf_bridge"), "NNLS blend on EmoBank dev (arousal)"),
    Stage("teacher", teacher.run, ("embeddings", "emobank_proxy"), "stacked EmoBank teacher per sentence"),
    Stage(
        "parlasent",
        parlasent.run,
        ("embeddings", "emobank_proxy", "portable_models", "sentence_lexicon", "blend", "teacher"),
        "valence stack weighted on ParlaSent labels",
    ),
    Stage("submission", submission.run, ("parlasent", "blend"), "v8 valence + blend arousal, rescaled"),
)
STAGE_NAMES = tuple(stage.name for stage in STAGES)


def active_stages(cfg: PipelineConfig) -> list[Stage]:
    """The stages of this run: ``sample`` exists only when ``cfg.n_rows`` is set."""
    return [stage for stage in STAGES if stage.name != "sample" or cfg.n_rows is not None]


def is_cached(cfg: PipelineConfig, stage: Stage) -> bool:
    marker = cfg.stage_dir(stage.name) / ".stage.json"
    if not marker.exists():
        return False
    return json.loads(marker.read_text(encoding="utf-8")).get("config") == cfg.cache_key()


def run_stage(cfg: PipelineConfig, name: str, force: bool = False) -> bool:
    """Run one stage unless its cached output is valid. Returns True if it ran.

    The caller is responsible for running upstream stages first (``run_pipeline`` does).
    """
    stage = next(stage for stage in STAGES if stage.name == name)
    if not force and is_cached(cfg, stage):
        print(f"[{name}] reusing {cfg.stage_dir(name)}", flush=True)
        return False
    print(f"[{name}] {stage.description}", flush=True)
    start = time.perf_counter()
    output_dir = cfg.stage_dir(name)
    output_dir.mkdir(parents=True, exist_ok=True)
    stage.run(cfg)
    marker = {"stage": name, "config": cfg.cache_key()}
    (output_dir / ".stage.json").write_text(json.dumps(marker, indent=2), encoding="utf-8")
    print(f"[{name}] done in {time.perf_counter() - start:.0f}s", flush=True)
    return True


def run_pipeline(cfg: PipelineConfig, force: Iterable[str] = ()) -> dict[str, bool]:
    """Run every stage in order, reusing cached outputs where possible.

    A stage reruns if it is in ``force``, its cache is missing or stale, or an
    upstream stage reran. Returns, for each stage, whether it ran.
    """
    data.check_inputs(cfg)
    forced = set(force)
    unknown = forced - set(STAGE_NAMES)
    if unknown:
        raise ValueError(f"unknown stages: {sorted(unknown)}")
    ran: dict[str, bool] = {}
    start = time.perf_counter()
    for stage in active_stages(cfg):
        upstream_ran = any(ran.get(name, False) for name in stage.upstream)
        ran[stage.name] = run_stage(cfg, stage.name, force=stage.name in forced or upstream_ran)
    print(f"pipeline finished in {time.perf_counter() - start:.0f}s: {cfg.stage_dir('submission') / 'submission.csv'}", flush=True)
    return ran
