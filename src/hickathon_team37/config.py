"""Run configuration shared by every pipeline stage.

A single :class:`PipelineConfig` replaces the per-script command-line options of
earlier versions. It holds what changes between runs: where the data lives,
whether to run on a sample, the seed and the worker count. Model
hyperparameters are module-level constants next to the models they configure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    """Paths and run options.

    Attributes:
        data_dir: competition CSVs plus ``lexicons/``, ``emobank/`` and ``parlasent/``.
        output_root: parent folder of every run directory.
        n_rows: if set, run on the first ``n_rows // 4`` rows of each source in
            each split instead of the full data.
        seed: random seed for sampling and every model.
        workers: CPU workers for Word2Vec and the sentence lexicon. It changes
            speed, not results (except Word2Vec, which is only deterministic with 1).
    """

    data_dir: Path = Path("data")
    output_root: Path = Path("outputs")
    n_rows: int | None = None
    seed: int = 42
    workers: int = 8

    # ------------------------------------------------------------------ resources
    @property
    def lexicon_dir(self) -> Path:
        return self.data_dir / "lexicons"

    @property
    def emobank_path(self) -> Path:
        return self.data_dir / "emobank" / "emobank.csv"

    @property
    def parlasent_dir(self) -> Path:
        return self.data_dir / "parlasent"

    # ------------------------------------------------------------------ run layout
    @property
    def run_dir(self) -> Path:
        """``outputs/full`` or ``outputs/sample_<n>``, so a demo never overwrites a full run."""
        return self.output_root / (
            "full" if self.n_rows is None else f"sample_{self.n_rows}"
        )

    @property
    def input_dir(self) -> Path:
        """Folder holding the competition CSVs that stages read (the sample, if any)."""
        return self.data_dir if self.n_rows is None else self.stage_dir("sample")

    def stage_dir(self, stage: str) -> Path:
        return self.run_dir / stage

    def cache_key(self) -> dict[str, object]:
        """Options that change results. ``workers`` is left out: it only changes speed."""
        return {
            "data_dir": str(self.data_dir),
            "n_rows": self.n_rows,
            "seed": self.seed,
        }
