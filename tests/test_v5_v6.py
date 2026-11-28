import unittest

import numpy as np
import pandas as pd

from hickathon_team37.chunk_scores import explode_sentences, weighted_by_row
from hickathon_team37.final_submission import combine, standardise


class FinalSubmissionTests(unittest.TestCase):
    def test_equal_share_is_rescaled_z_average(self) -> None:
        rng = np.random.default_rng(0)
        v3, v4 = rng.normal(0.5, 0.1, 500), rng.normal(0.3, 0.02, 500)
        reference = {"mean": 0.49, "std": 0.085}
        result = combine(v3, v4, 0.5, reference)
        expected = 0.5 * standardise(v3) + 0.5 * standardise(v4)
        expected = (expected - expected.mean()) / expected.std() * 0.085 + 0.49
        np.testing.assert_allclose(result, np.clip(expected, 0, 1), atol=1e-12)
        self.assertAlmostEqual(result.mean(), 0.49, places=3)
        self.assertAlmostEqual(result.std(), 0.085, places=3)

    def test_share_one_returns_v3_ranking(self) -> None:
        v3 = np.array([0.1, 0.5, 0.3, 0.9])
        result = combine(v3, np.array([0.9, 0.1, 0.5, 0.3]), 1.0, {"mean": 0.5, "std": 0.1})
        self.assertEqual(list(np.argsort(result)), list(np.argsort(v3)))


class ChunkScoreTests(unittest.TestCase):
    def test_explode_keeps_row_positions_and_word_counts(self) -> None:
        frame = pd.DataFrame(
            {
                "source": ["uk_commons", "senat", "uk_commons"],
                "clean_text": ["Good point. Terrible idea here!", None, "Hello"],
            }
        )
        sentences = explode_sentences(frame)
        self.assertEqual(sentences["row"].tolist(), [0, 0, 2])
        self.assertEqual(sentences["words"].tolist(), [2.0, 3.0, 1.0])

    def test_word_weighted_mean_with_missing_rows(self) -> None:
        sentences = pd.DataFrame({"row": [0, 0, 2], "words": [1.0, 3.0, 2.0]})
        scores = pd.DataFrame({"emo_emb_valence": [0.2, 0.6, 0.9], "emo_tfidf_valence": [np.nan, 0.4, 0.1]})
        result = weighted_by_row(sentences, scores, n_rows=3)
        self.assertAlmostEqual(result.loc[0, "emo_emb_valence"], (0.2 * 1 + 0.6 * 3) / 4)
        self.assertAlmostEqual(result.loc[0, "emo_tfidf_valence"], 0.4)  # NaN sentence ignored
        self.assertTrue(np.isnan(result.loc[1, "emo_emb_valence"]))  # no sentences -> fallback later
        self.assertEqual(result["chunk_words"].tolist(), [4.0, 0.0, 2.0])


if __name__ == "__main__":
    unittest.main()
