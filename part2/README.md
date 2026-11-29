# Part 2: Chamber Clash

Theme: *notable differences in emotionality between parliaments, using the companion measures.*

Our angle: **is it the people or the protocol?** Chambers differ far more in address rules and transcription conventions (148× in exclamation marks, 18× in "you") than in emotion (about 3% in arousal). Once topics are matched, the real differences are consistent "personalities". We turned the 50 chamber × topic profiles into a Top-Trumps card game with a trap stat.

## Deliverables

| Deliverable | File |
|---|---|
| Demo (public link for the jury, no account needed) | https://adevilleroche.github.io/hickathon-team37/ (GitHub Pages, `gh-pages` branch = `demo/site/`) |
| Demo (offline .html, same as the public link) | `demo/site/index.html` |
| Demo (claude.ai artifact, with live leaderboard and Speaker's voice) | built from `demo/index.html`, see the team chat for the link |
| Plain-language explainer for the pitch | `report/part2_explained_for_pitch.txt` |
| White Book (1 page, hard limit) | `../reports/part2/whitebook.pdf` (source `whitebook.tex`) |
| Pitch script (3 min) | `report/pitch_script.md` |

## Rebuild

Needs the Part 1 outputs in `outputs/emobank_portable/` (`uv run python run_pipeline.py`) and the competition data in `data/`, including `x_Italia.csv` and `dictionnaire_thematiques_parlement.xlsx`.

```sh
uv run python part2/topics.py --sample            # eyeball topic tagging (optional)
uv run python part2/build_dataset.py --workers 12  # ~2 min: tags + scores 1.68M speeches -> part2/outputs/speeches.pkl
uv run python part2/build_deck.py                  # cards, analysis, figures -> part2/outputs/deck.json, figures/
uv run python part2/demo/build_demo.py             # inlines deck.json + join QR into demo/template.html ->
                                                   #   demo/index.html (artifact body) and demo/site/index.html (standalone page)
                                                   # (--join-url <link> to point the QR elsewhere, --site-url for preview tags)
uv run python part2/drift.py                       # protocol-drift analysis + White Book numbers/figures
make -C reports part2                              # whitebook.pdf; fails if it exceeds 1 page
```

## Files

- `topics.py`: trilingual theme-dictionary tagger. It matches each speech in its native language, counts polysemous terms half, drops procedure words, and accent-folds Italian.
- `build_dataset.py`: builds one speech-level table for the 5 chambers (no text kept). Valence and arousal come from the Part 1 portable EmoBank models (mean of the calibrated Ridge and LightGBM), so every chamber, Italy included, gets the same yardstick.
- `build_deck.py`: 50 chamber × topic cards with 7 percentile stats and auto-written "tells", η² protocol-vs-mood analysis, the topic-matched ranking, the yearly trend, and the report figures.
- `drift.py`: is Parliament heating up, or is the transcript? Within each chamber, the yearly arousal trend is re-estimated with length, topic and six protocol/transcription markers held fixed (year-block bootstrap), plus protocol regime breaks and event windows (2008, 2016, 2020). It also writes every number the White Book quotes to `reports/part2/numbers.tex`.
- `demo/template.html`: the game (vanilla JS, no libraries).
  - Solo vs the computer at three levels.
  - Seeded ceremony challenge with a shared leaderboard (artifact `db` capability). Outside claude.ai it becomes a
    fixed-hand challenge with a par score (the best possible score on the 10 seeded hands).
  - Voice of the Speaker (artifact `tts` capability) announcing calls and verdicts; hidden when unavailable.
  - "Show join QR" overlay for the ceremony, plus `#pitch`, which deals a fixed opening for the video.
  - Explore tab and method notes.

## Data use

The demo contains aggregates only: no speech text and no individuals. This follows the competition rules on personal data and redistribution.

## Deploying the public link

`gh-pages` is an orphan branch that holds only the contents of `demo/site/` (index.html, og.png, .nojekyll).
After rebuilding, refresh it with a worktree:

```sh
git worktree add /tmp/cc-pages gh-pages
cp part2/demo/site/index.html part2/demo/site/og.png part2/demo/site/.nojekyll /tmp/cc-pages/
git -C /tmp/cc-pages commit -am "Update demo" && git -C /tmp/cc-pages push origin gh-pages
git worktree remove /tmp/cc-pages
```
