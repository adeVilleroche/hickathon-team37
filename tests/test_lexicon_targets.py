import unittest

import numpy as np
import pandas as pd

from hickathon_team37 import lexicon_targets as targets


class LexiconTargetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_en_lexicon = targets._EN_LEXICON
        self.previous_fr_lexicon = targets._FR_LEXICON
        targets._EN_LEXICON = {
            "good": (0.8, 0.6),
            "bad": (0.2, 0.4),
        }
        targets._FR_LEXICON = {
            targets.normalized_french("école"): (0.7, 0.3),
        }

    def tearDown(self) -> None:
        targets._EN_LEXICON = self.previous_en_lexicon
        targets._FR_LEXICON = self.previous_fr_lexicon

    def test_scoring_counts_hits_and_coverage(self) -> None:
        score = targets.score_tokens(["good", "unknown"], "en")

        self.assertIsNotNone(score)
        assert score is not None
        self.assertEqual(score[:4], (0.8, 0.6, 2, 1))
        self.assertEqual(score[5], 0.5)

    def test_french_accents_and_source_language(self) -> None:
        row = targets.build_row(3, "assemblee", "École.")

        self.assertAlmostEqual(row["proxy_valence"], 0.7)
        self.assertAlmostEqual(row["proxy_arousal"], 0.3)

    def test_hit_weighted_mean_matches_chunk_hits(self) -> None:
        chunks = [
            (0.2, 0.3, 5, 1, 0.1, 0.2),
            (0.8, 0.7, 5, 3, 0.2, 0.6),
        ]

        result = targets.aggregate_chunks(chunks, "sent")

        self.assertAlmostEqual(result["sent_hit_V"], 0.65)
        self.assertAlmostEqual(result["sent_hit_A"], 0.6)
        self.assertAlmostEqual(result["sent_uniform_V"], 0.5)

    def test_no_hits_use_explicit_neutral_proxy(self) -> None:
        row = targets.build_row(4, "uk_commons", "unmatchedword")

        self.assertEqual(row["proxy_valence"], 0.5)
        self.assertEqual(row["proxy_arousal"], 0.5)
        self.assertEqual(row["has_lexicon_hits"], 0.0)
        self.assertTrue(np.isnan(row["sent_hit_V"]))

    def test_windows_partition_tokens_without_overlap(self) -> None:
        for size in (0, 1, 100, 101, 150, 151):
            tokens = [str(index) for index in range(size)]
            chunks = targets.window_chunks(tokens)

            self.assertEqual([token for chunk in chunks for token in chunk], tokens)
            self.assertTrue(all(0 < len(chunk) <= targets.WINDOW_SIZE for chunk in chunks))

    def test_unknown_sources_fail_explicitly(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported source"):
            targets.build_row(5, "italia", "Testo.")

    def test_csv_column_order_does_not_change_record_fields(self) -> None:
        frame = pd.DataFrame(
            {
                "clean_text": ["A speech."],
                "id": [12],
                "source": ["uk_commons"],
            }
        )

        self.assertEqual(
            targets.records_from_frame(frame),
            [(12, "uk_commons", "A speech.")],
        )


if __name__ == "__main__":
    unittest.main()
