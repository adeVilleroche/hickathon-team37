"""Text utilities, sentence aggregation and the stratified sample."""

import unittest

import numpy as np
import pandas as pd

from hickathon_team37.data import sample_positions
from hickathon_team37.metrics import standardise
from hickathon_team37.text import embedding_tokens, explode_sentences, sentence_chunks, translate_tokens, weighted_by_row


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


class TextTests(unittest.TestCase):
    def test_embedding_tokens_are_lowercase_and_accent_free(self) -> None:
        self.assertEqual(embedding_tokens("L'élève a RÉUSSI, 3 fois."), ["l", "eleve", "a", "reussi", "fois"])
        self.assertEqual(embedding_tokens(None), [])

    def test_sentence_chunks_split_on_end_punctuation_and_newlines(self) -> None:
        self.assertEqual(sentence_chunks("Yes. No! Maybe?\nFine"), ["Yes.", "No!", "Maybe?", "Fine"])

    def test_translation_keeps_unknown_words(self) -> None:
        self.assertEqual(translate_tokens("Très bonne idée Dupont", {"bonne": "good", "idee": "idea"}), "tres good idea dupont")


class SampleTests(unittest.TestCase):
    def test_sample_is_stratified_ordered_and_seeded(self) -> None:
        sources = pd.Series(["assemblee"] * 100 + ["senat"] * 100 + ["uk_commons"] * 100 + ["us_congress"] * 100)
        positions = sample_positions(sources, 40, seed=42)
        self.assertEqual(sources.iloc[positions].value_counts().tolist(), [10, 10, 10, 10])
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(positions, sample_positions(sources, 40, seed=42))
        self.assertNotEqual(positions, sample_positions(sources, 40, seed=7))


class StandardiseTests(unittest.TestCase):
    def test_columns_get_zero_mean_unit_std(self) -> None:
        values = np.random.default_rng(0).normal([1.0, -3.0], [2.0, 0.5], size=(500, 2))
        z = standardise(values)
        np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(z.std(axis=0), 1.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
