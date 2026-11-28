import unittest

import numpy as np
import pandas as pd

from hickathon_team37 import portable_features as pf
from hickathon_team37.blend_targets import apply_blend, english_rehearsal, fit_blend, rescale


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


class BlendTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        n = 400
        truth = rng.normal(0.5, 0.1, n)
        self.frame = pd.DataFrame(
            {
                "id": np.arange(n),
                "split": np.where(np.arange(n) < n // 2, "dev", "test"),
                "valence": truth,
                "arousal": truth,
                # "good" carries signal on a shifted scale, "noise" none.
                "good_valence": 2.0 * truth + rng.normal(0, 0.05, n) - 0.3,
                "noise_valence": rng.normal(0.5, 0.1, n),
            }
        )

    def test_weights_favour_informative_component(self) -> None:
        blend = fit_blend(self.frame, ["good", "noise"], "valence")
        self.assertGreater(blend["weights"]["good"], 5 * blend["weights"]["noise"])
        self.assertGreater(blend["emobank_test_ccc"]["blend_rescaled"], 0.8)

    def test_missing_component_redistributes_weight(self) -> None:
        blend = fit_blend(self.frame, ["good", "noise"], "valence")
        frame = self.frame.copy()
        frame.loc[:9, "noise_valence"] = np.nan
        values = apply_blend(frame, ["good", "noise"], "valence", blend)
        self.assertTrue(np.isfinite(values).all())

    def test_rehearsal_scores_bridge_against_real_tfidf(self) -> None:
        frame = self.frame.rename(columns={"good_valence": "tfidf_valence"})
        frame["arousal"] = frame["valence"]
        frame["tfidf_arousal"] = frame["tfidf_valence"]
        frame["noise_arousal"] = frame["noise_valence"]
        blends = {axis: fit_blend(frame, ["tfidf", "noise"], axis) for axis in ("valence", "arousal")}
        test = frame[frame["split"] == "test"].copy()
        test["source"] = "uk_commons"
        test["bridge_trained_on"] = False
        for axis in ("valence", "arousal"):
            test[f"tfidf_real_{axis}"] = test[f"tfidf_{axis}"]
            test[f"tfidf_bridge_{axis}"] = test[f"tfidf_{axis}"]  # a perfect bridge
        report = english_rehearsal(test, ["tfidf", "noise"], blends)
        self.assertAlmostEqual(report["valence"]["r_bridge_vs_real"], 1.0, places=10)
        self.assertLess(report["valence"]["r_none_vs_real"], 0.9)

    def test_per_language_rescale_aligns_sources(self) -> None:
        values = np.concatenate([np.full(50, 0.2), np.full(50, 0.8)]) + np.tile(np.linspace(-0.01, 0.01, 50), 2)
        sources = np.array(["assemblee"] * 50 + ["uk_commons"] * 50)
        scaled = rescale(values, sources, {"mean": 0.5, "std": 0.08}, per_language=True)
        self.assertAlmostEqual(scaled[:50].mean(), scaled[50:].mean(), places=6)
        self.assertAlmostEqual(scaled.std(), 0.08, places=4)


if __name__ == "__main__":
    unittest.main()
