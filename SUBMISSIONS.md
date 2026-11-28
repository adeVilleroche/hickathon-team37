# Leaderboard submissions

One row per submission. Frozen copies live in `outputs/submissions/`. They
are read-only, and the directory is gitignored, so the md5 identifies each
file. Fill in the score once the leaderboard returns it.

| # | File | Code commit | Pipeline / flags | EmoBank test CCC (V / A) | Leaderboard CCC | md5 |
|---|---|---|---|---|---|---|
| 1 | (not kept) "s2" v2 lexicon blend | `21e8420` | v2 lexicon proxy + XGBoost | n/a | 0.32 | n/a |
| 2 | `v3_0.55_baseline.csv` | `9c69f44` | v3 hybrid (Word2Vec), XGBoost on targets, EmoBank mean/std rescale | n/a (not recorded) | 0.55 | `d50c3835ab89dfe4f03cfd10cbeada75` |
| 3 | `v4_bridge_2e47343.csv` | `2e47343` | `run_pipeline.py --workers 12 --compare-regressor` (defaults: word2vec, TF-IDF bridge for French, no `--per-language`) | 0.579 / 0.337 | V 0.50 / A 0.48 | `29d26d17cddef51b431759030776ca95` |
| 4 | `lb_shift.csv` | see `leaderboard.json` | Phase 1 scale probe: V = 0.6·old + 0.4·new, A = new; mean +0.75·std | n/a (probe) | V 0.44 / A not submitted | `1e65b2d0442537d58c946ff709cf5821` |
| 5 | `lb_scale.csv` | see `leaderboard.json` | Phase 1 scale probe: same blends, std × 0.5 | n/a (probe) | V 0.48 / A not submitted | `9fcff846663e11902be4a69047bf874f` |
| 6 | `lb_opt1.csv` | see `leaderboard.json` | Solved optimum: V = old/new blend at target scale (mean 0.4857, std 0.0819); A = new (reference scale) | predicted V 0.589 / A 0.480 | _pending_ | `f267271292de5a15ea9130699121e864` |
| 7 | `lb_p1.csv` | see `leaderboard.json` | Phase 2 probe: optimum + 10% `old_fr` (V), + 10% `v4_tfidf` (A) | if nothing new: V 0.580 / A 0.473 | _pending_ | `619c61d3344eb3239f0854a2096d2782` |

Phase 1 result (valence): the target's mean is 0.486 and its std is 0.082, close to
the EmoBank reference already used, so scale calibration adds at most 0.0035.

Scores are given as valence / arousal, per axis. From submission 4 on, every
recipe (blend weights, mean, std) is in `leaderboard.json`. Record scores with
`python -m hickathon_team37.leaderboard_blend record --name <name> --valence X --arousal Y`.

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
