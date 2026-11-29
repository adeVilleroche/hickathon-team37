"""Pipeline wiring: stage order, configuration and the submission format."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from hickathon_team37.config import PipelineConfig
from hickathon_team37.pipeline import STAGES, active_stages, is_cached
from hickathon_team37.submission import SUBMISSION_COLUMNS, build_submission


class StageGraphTests(unittest.TestCase):
    def test_every_upstream_stage_runs_earlier(self) -> None:
        seen: set[str] = set()
        for stage in STAGES:
            self.assertTrue(set(stage.upstream) <= seen, f"{stage.name} reads a later stage")
            seen.add(stage.name)

    def test_sample_stage_only_in_sample_runs(self) -> None:
        self.assertNotIn("sample", [s.name for s in active_stages(PipelineConfig())])
        self.assertEqual(active_stages(PipelineConfig(n_rows=100))[0].name, "sample")

    def test_sample_runs_have_their_own_directory(self) -> None:
        self.assertEqual(PipelineConfig().run_dir, Path("outputs/full"))
        self.assertEqual(PipelineConfig(n_rows=10_000).run_dir, Path("outputs/sample_10000"))
        self.assertEqual(PipelineConfig(n_rows=10_000).input_dir, Path("outputs/sample_10000/sample"))

    def test_worker_count_does_not_invalidate_the_cache(self) -> None:
        self.assertEqual(PipelineConfig(workers=1).cache_key(), PipelineConfig(workers=16).cache_key())
        self.assertNotEqual(PipelineConfig(seed=1).cache_key(), PipelineConfig(seed=2).cache_key())

    def test_cache_marker_must_match_config(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            cfg = PipelineConfig(output_root=Path(root))
            stage = STAGES[1]
            self.assertFalse(is_cached(cfg, stage))
            cfg.stage_dir(stage.name).mkdir(parents=True)
            (cfg.stage_dir(stage.name) / ".stage.json").write_text(f'{{"config": {{"data_dir": "data", "n_rows": null, "seed": {cfg.seed}}}}}')
            self.assertTrue(is_cached(cfg, stage))
            self.assertFalse(is_cached(PipelineConfig(output_root=Path(root), seed=7), stage))


class SubmissionTests(unittest.TestCase):
    def test_submission_follows_template_order_and_reference_scale(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            cfg = PipelineConfig(data_dir=Path(root) / "data", output_root=Path(root) / "out")
            cfg.data_dir.mkdir()
            ids = np.array([5, 3, 9, 1])
            pd.DataFrame({"id": ids, **{column: 0 for column in SUBMISSION_COLUMNS.values()}}).to_csv(
                cfg.data_dir / "y_test_zero.csv", index=False
            )
            for stage in ("emobank_proxy", "parlasent", "blend"):
                cfg.stage_dir(stage).mkdir(parents=True)
            reference = {axis: {"mean": 0.5, "std": 0.1} for axis in ("valence", "arousal")}
            (cfg.stage_dir("emobank_proxy") / "calibration.json").write_text(pd.Series({"reference": reference}).to_json())
            shuffled = ids[::-1]
            pd.DataFrame({"id": shuffled, "proxy_valence_v8": [0.1, 0.2, 0.3, 0.4]}).to_csv(cfg.stage_dir("parlasent") / "test_targets.csv", index=False)
            pd.DataFrame({"id": shuffled, "proxy_arousal_v4": [0.4, 0.3, 0.2, 0.1]}).to_csv(cfg.stage_dir("blend") / "test_targets.csv", index=False)
            submission = build_submission(cfg)
            self.assertEqual(submission["id"].tolist(), ids.tolist())
            self.assertEqual(list(submission.columns), ["id", *SUBMISSION_COLUMNS.values()])
            valence = submission[SUBMISSION_COLUMNS["valence"]]
            self.assertAlmostEqual(valence.mean(), 0.5)
            self.assertAlmostEqual(valence.std(ddof=0), 0.1)
            self.assertTrue(valence.is_monotonic_decreasing)  # template order 5, 3, 9, 1 had raw 0.4, 0.3, 0.2, 0.1


if __name__ == "__main__":
    unittest.main()
