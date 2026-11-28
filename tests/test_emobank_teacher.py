import unittest

import numpy as np

from hickathon_team37.emobank_teacher import map_to_reference, punctuation_frame, strip_punctuation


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
