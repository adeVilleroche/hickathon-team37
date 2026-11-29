"""Hand-built features: organizer-style NRC features and punctuation cues."""

import unittest

import numpy as np

from hickathon_team37.features import portable as pf
from hickathon_team37.features.punctuation import map_to_reference, punctuation_frame, strip_punctuation


class PortableFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        pf.set_lexicon(
            {
                "good": (0.9, 0.6, 0.6),
                "terrible": (0.05, 0.8, 0.4),
                "table": (0.5, 0.3, 0.5),
            }
        )

    def test_matches_dictionary_formulas(self) -> None:
        row = pf.compute_features("The good table is not terrible!")
        self.assertAlmostEqual(row["nrc_word_coverage"], 3 / 6)
        self.assertAlmostEqual(row["nrc_V_mean"], (0.9 + 0.5 + 0.05) / 3)
        self.assertAlmostEqual(row["nrc_V_fraction_above_060"], 1 / 3)
        self.assertAlmostEqual(row["ctx_extreme_negative_fraction"], 1 / 3)
        # "terrible" sits inside the 4-token scope after "not".
        self.assertAlmostEqual(row["ctx_negation_scope_hit_fraction"], 1 / 3)
        self.assertAlmostEqual(row["ctx_negation_scope_valence_mean"], 0.05)
        # Adjacent matched pair good/table: neither is a mixed-valence pair.
        self.assertEqual(row["ctx_mixed_valence_local_fraction"], 0.0)

    def test_no_hits_uses_documented_fallbacks(self) -> None:
        row = pf.compute_features("Nothing matches here")
        self.assertEqual(row["nrc_V_mean"], 0.5)
        self.assertEqual(row["nrc_V_std"], 0.0)
        self.assertEqual(row["nrc_A_fraction_above_060"], 0.0)
        self.assertEqual(row["ctx_arousal_mean_negative"], 0.5)
        self.assertEqual(set(row), set(pf.PORTABLE_COLUMNS))

    def test_transfer_set_excludes_length_and_punctuation_features(self) -> None:
        self.assertNotIn("nrc_V_max", pf.TRANSFER_COLUMNS)
        self.assertNotIn("ctx_before_exclamation_arousal_mean", pf.TRANSFER_COLUMNS)
        self.assertIn("nrc_V_mean", pf.TRANSFER_COLUMNS)


class PunctuationTests(unittest.TestCase):
    def test_strip_removes_only_emphasis_punctuation(self) -> None:
        self.assertEqual(strip_punctuation(["Non ! Vraiment... ok?"]), ["Non   Vraiment  ok "])

    def test_punctuation_densities(self) -> None:
        frame = punctuation_frame(["Very GOOD ! Really ?", "plain words"])
        self.assertAlmostEqual(frame.loc[0, "excl"], 1 / 5)
        self.assertAlmostEqual(frame.loc[0, "caps"], 1 / 5)
        self.assertEqual(frame.loc[1, "has_excl"], 0.0)


class ReferenceMappingTests(unittest.TestCase):
    def test_each_group_takes_the_reference_distribution(self) -> None:
        rng = np.random.default_rng(0)
        reference = rng.exponential(0.01, 5000)
        heavy = rng.exponential(0.1, 3000)  # e.g. French transcripts: 10x more "!"
        light = rng.exponential(0.001, 3000)
        values = np.concatenate([heavy, light])
        groups = np.array(["fr"] * 3000 + ["en"] * 3000)
        mapped = map_to_reference(values, groups, reference)
        for group in ("fr", "en"):
            part = mapped[groups == group]
            self.assertAlmostEqual(np.median(part), np.median(reference), delta=0.002)
        # Order within a group is preserved.
        self.assertTrue(np.all(np.diff(mapped[:3000][np.argsort(heavy)]) >= -1e-12))

    def test_all_ties_map_to_the_reference_median(self) -> None:
        reference = np.array([0.0] * 80 + [0.05] * 20)  # most EmoBank sentences have no "!"
        mapped = map_to_reference(np.zeros(10), np.array(["us"] * 10), reference)
        self.assertTrue(np.all(mapped == 0.0))


if __name__ == "__main__":
    unittest.main()
