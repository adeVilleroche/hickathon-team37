import unittest

from hickathon_team37.ablation import (
    GROUP_NAMES,
    is_mean_weight_column,
    is_structural_column,
    select_features,
)

BASE_ALL = [
    "nrc_V_mean",
    "nrc_A_mean",
    "glove_mean_00",
    "ctx_valence_abs_neutral_q90",
    "log_n_words",
    "en_negation_density",
]
CHUNK_ALL = [
    "sent_uniform_V",
    "sent_len_V",
    "sent_hit_V",
    "sent_hit_A",
    "sent_int_V",
    "sent_sal_V",
    "sent_rel_V",
    "sent_std_hit_V",
    "sent_q90_V",
    "sent_n_chunks",
    "sent_total_words",
    "sent_total_hits",
    "sent_coverage",
    "win100_hit_V",
    "win100_hit_A",
    "win100_uniform_A",
    "win100_q90_A",
    "win100_n_chunks",
    "win100_coverage",
]
VALUE_COLUMNS = {
    column for column in CHUNK_ALL if column.endswith(("_V", "_A"))
}
STRUCTURAL_COLUMNS = set(CHUNK_ALL) - VALUE_COLUMNS


class FeatureSelectorTests(unittest.TestCase):
    def test_no_group_exposes_direct_label_features(self) -> None:
        for group in GROUP_NAMES:
            base, chunk = select_features(BASE_ALL, CHUNK_ALL, group)
            self.assertNotIn("sent_hit_V", base + chunk, msg=group)
            self.assertNotIn("sent_hit_A", base + chunk, msg=group)

    def test_drop_exact_copy_removes_window_hit_columns(self) -> None:
        _, chunk = select_features(BASE_ALL, CHUNK_ALL, "drop_exact_copy")
        self.assertNotIn("win100_hit_V", chunk)
        self.assertNotIn("win100_hit_A", chunk)
        self.assertIn("win100_uniform_A", chunk)
        self.assertIn("win100_n_chunks", chunk)

    def test_drop_mean_copies_keeps_dispersion_and_structure(self) -> None:
        _, chunk = select_features(BASE_ALL, CHUNK_ALL, "drop_mean_copies")
        for column in ("sent_uniform_V", "sent_len_V", "sent_int_V", "sent_sal_V", "sent_rel_V", "win100_hit_V"):
            self.assertNotIn(column, chunk)
        self.assertIn("sent_std_hit_V", chunk)
        self.assertIn("sent_q90_V", chunk)
        self.assertIn("win100_q90_A", chunk)
        self.assertTrue(STRUCTURAL_COLUMNS.issubset(set(chunk)))

    def test_base_plus_structure_keeps_only_structural_chunk_columns(self) -> None:
        base, chunk = select_features(BASE_ALL, CHUNK_ALL, "base_plus_structure")
        self.assertEqual(base, BASE_ALL)
        self.assertEqual(set(chunk), STRUCTURAL_COLUMNS)

    def test_base_only_has_no_chunk_columns(self) -> None:
        base, chunk = select_features(BASE_ALL, CHUNK_ALL, "base_only")
        self.assertEqual(base, BASE_ALL)
        self.assertEqual(chunk, [])

    def test_non_lexicon_drops_nrc_columns(self) -> None:
        base, chunk = select_features(BASE_ALL, CHUNK_ALL, "non_lexicon")
        self.assertNotIn("nrc_V_mean", base)
        self.assertNotIn("nrc_A_mean", base)
        self.assertIn("glove_mean_00", base)
        self.assertEqual(chunk, [])

    def test_non_lexicon_plus_structure(self) -> None:
        base, chunk = select_features(
            BASE_ALL, CHUNK_ALL, "non_lexicon_plus_structure"
        )
        self.assertNotIn("nrc_V_mean", base)
        self.assertEqual(set(chunk), STRUCTURAL_COLUMNS)

    def test_unknown_group_raises(self) -> None:
        with self.assertRaises(ValueError):
            select_features(BASE_ALL, CHUNK_ALL, "not_a_group")

    def test_column_helpers(self) -> None:
        self.assertTrue(is_mean_weight_column("sent_hit_V"))
        self.assertTrue(is_mean_weight_column("win100_uniform_A"))
        self.assertFalse(is_mean_weight_column("sent_std_hit_V"))
        self.assertFalse(is_mean_weight_column("sent_q90_A"))
        self.assertTrue(is_structural_column("sent_n_chunks"))
        self.assertTrue(is_structural_column("win100_coverage"))
        self.assertFalse(is_structural_column("sent_hit_V"))


if __name__ == "__main__":
    unittest.main()
