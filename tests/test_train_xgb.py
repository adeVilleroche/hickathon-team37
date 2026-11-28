import argparse
from contextlib import redirect_stdout
from io import StringIO
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from hickathon_team37.train_xgb import (
    SUBMISSION_TARGETS,
    chunk_feature_columns,
    train_target,
    validate_submission,
)


class ProxyModelTests(unittest.TestCase):
    def test_single_row_validation_reports_r2_as_unavailable(self) -> None:
        args = argparse.Namespace(
            cv_folds=1,
            val_fraction=0.5,
            seed=42,
            max_rounds=2,
            early_stopping_rounds=1,
            verbose_eval=False,
            nthread=1,
            max_bin=16,
            max_depth=2,
            learning_rate=0.1,
        )
        metadata = pd.DataFrame(
            {
                "source": ["assemblee", "senat"],
                "date": ["2026-01-01", "2026-01-02"],
                "sent_coverage": [0.5, 0.5],
            }
        )
        output = StringIO()

        with redirect_stdout(output):
            prediction, metrics = train_target(
                "proxy_valence_v3",
                np.array([[0.0], [1.0]], dtype=np.float32),
                np.array([0.2, 0.8], dtype=np.float32),
                np.array([[0.5]], dtype=np.float32),
                np.array(["g1", "g2"]),
                metadata,
                args,
                None,
            )

        self.assertEqual(prediction.shape, (1,))
        self.assertIsNone(metrics["r2"])
        self.assertIn("R2=n/a", output.getvalue())

    def test_feature_selection_excludes_exact_label_aggregates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "targets.csv"
            path.write_text(
                "id,proxy_valence,proxy_arousal,sent_hit_V,sent_uniform_V,win100_hit_V\n",
                encoding="utf-8",
            )

            features = chunk_feature_columns(
                path, ("proxy_valence", "proxy_arousal")
            )

        self.assertNotIn("sent_hit_V", features)
        self.assertIn("sent_uniform_V", features)
        self.assertIn("win100_hit_V", features)

    def test_submission_requires_expected_ids_and_bounded_values(self) -> None:
        submission = pd.DataFrame(
            {
                "id": [10, 11],
                SUBMISSION_TARGETS[0]: [0.4, 0.6],
                SUBMISSION_TARGETS[1]: [0.3, 0.7],
            }
        )
        validate_submission(submission, np.array([10, 11]))

        with self.assertRaisesRegex(ValueError, "IDs"):
            validate_submission(submission, np.array([11, 10]))

        submission.loc[0, SUBMISSION_TARGETS[0]] = 1.1
        with self.assertRaisesRegex(ValueError, "must be in"):
            validate_submission(submission, np.array([10, 11]))


if __name__ == "__main__":
    unittest.main()
