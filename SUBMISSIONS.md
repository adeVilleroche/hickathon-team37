# Leaderboard submissions

One row per submission. Frozen copies live in `outputs/submissions/`. They
are read-only, and the directory is gitignored, so the md5 identifies each
file. Fill in the score once the leaderboard returns it.

| # | File | Code commit | Pipeline / flags | EmoBank test CCC (V / A) | Leaderboard CCC | md5 |
|---|---|---|---|---|---|---|
| 1 | (not kept) "s2" v2 lexicon blend | `21e8420` | v2 lexicon proxy + XGBoost | n/a | 0.32 | n/a |
| 2 | `v3_0.55_baseline.csv` | `9c69f44` | v3 hybrid (Word2Vec), XGBoost on targets, EmoBank mean/std rescale | n/a (not recorded) | 0.55 | `d50c3835ab89dfe4f03cfd10cbeada75` |
| 3 | `v4_bridge_2e47343.csv` | `2e47343` | `run_pipeline.py --workers 12 --compare-regressor` (defaults: word2vec, TF-IDF bridge for French, no `--per-language`) | 0.579 / 0.337 | _pending_ | `29d26d17cddef51b431759030776ca95` |

## Notes

- Submission 3 is the direct v4 blend, with no regressor on top. Valence
  and arousal are rescaled to the EmoBank dev mean/std (0.4905 / 0.0850 and
  0.5078 / 0.0628).
- Arousal varies slightly between pipeline reruns: word2vec is not
  deterministic with several workers, and arousal predictions correlate
  0.956 between two runs. A leaderboard change of about ±0.01 on arousal
  between reruns is noise.
- Before the next submission, if submission 3 scores below 0.55:
  - The likely cause is that the hidden target is closer to the lexicon
    scores the old pipeline leaned on than to EmoBank's human ratings.
  - Revert to submission 2 as the reference before trying the
    `--per-language` variant.
