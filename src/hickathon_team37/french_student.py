"""Bet 2: a native French sentence-level model distilled through the translation bridge (v8).

**Result: rejected.** In the English rehearsal (held-out source/date groups),
the per-sentence student tracked the teacher less closely than the
speech-level bridge it was trained from: valence r 0.908 vs 0.929, arousal
0.835 vs 0.879. A 50/50 mix added only +0.006 on valence. No submission was
built from it.

French speeches have good speech-level signal only through the organizers'
features computed on their English translation. Those cannot be split into
sentences. This stage:

1. **Bridge.** Trains LightGBM on English test rows to predict the v7 teacher's
   speech score (``proxy_*_v4_raw``) from the translation-side organizer
   features (``tfidf_bridge.translation_features``). The same features exist for
   French rows.
2. **Targets.** Applies the bridge to French *training* speeches.
3. **Student.** Trains a native French word+char TF-IDF Ridge on those
   speeches, with punctuation removed as in the teacher. It is applied
   sentence by sentence to French test speeches and word-weighted per speech.

**Rehearsal.** The same procedure runs on English with held-out source/date
groups: the bridge is fitted on the other groups, and the student is trained on
English training speeches. It measures whether the per-sentence student tracks
the real teacher's chunk score better than the speech-level bridge alone.

**Output.** ``targets_v8/test_targets.csv`` copies the v7 teacher. French rows
are replaced by an equal-weight average of the standardised teacher and
student, restored to the teacher's French mean and std. The French share is a
fixed design choice, not tuned on scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from hickathon_team37.chunk_scores import explode_sentences, weighted_by_row
from hickathon_team37.embeddings import SOURCE_LANGUAGE
from hickathon_team37.emobank_teacher import strip_punctuation
from hickathon_team37.metrics import calibrate_to_reference
from hickathon_team37.tfidf_bridge import translation_features

AXES = ("valence", "arousal")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--teacher-dir", type=Path, default=Path("outputs/targets_v7"))
    parser.add_argument("--reference", type=Path, default=Path("outputs/emobank_w2v/calibration.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/targets_v8"))
    parser.add_argument("--student-rows", type=int, default=300_000, help="training speeches per language for the student")
    parser.add_argument("--french-share", type=float, default=0.5)
    parser.add_argument("--nthread", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def new_bridge(args: argparse.Namespace) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=1500, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, n_jobs=args.nthread, random_state=args.seed, verbose=-1,
    )


def fit_student(texts: list[str], targets: np.ndarray) -> tuple[list[TfidfVectorizer], Ridge]:
    vectorizers = [
        TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=300_000, sublinear_tf=True, strip_accents="unicode", dtype=np.float32),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, max_features=200_000, sublinear_tf=True, strip_accents="unicode", dtype=np.float32),
    ]
    cleaned = strip_punctuation(texts)
    X = sparse.hstack([v.fit_transform(cleaned) for v in vectorizers]).tocsr()
    model = Ridge(alpha=3.0, solver="sparse_cg").fit(X, targets)
    return vectorizers, model


def student_per_speech(vectorizers: list[TfidfVectorizer], model: Ridge, speeches: pd.DataFrame, batch: int = 200_000) -> np.ndarray:
    sentences = explode_sentences(speeches).reset_index(drop=True)
    scores = np.empty(len(sentences))
    for start in range(0, len(sentences), batch):
        texts = strip_punctuation(sentences["clean_text"].iloc[start : start + batch].tolist())
        X = sparse.hstack([v.transform(texts) for v in vectorizers]).tocsr()
        scores[start : start + batch] = model.predict(X)
    values = weighted_by_row(sentences, pd.DataFrame({"s": scores}), len(speeches))["s"].to_numpy()
    return np.where(np.isfinite(values), values, np.nanmean(values))


def group_holdout(frame: pd.DataFrame, seed: int, fraction: float = 0.3) -> np.ndarray:
    groups = (frame["source"].astype(str) + "_" + frame["date"].astype(str)).to_numpy()
    unique = np.unique(groups)
    held = np.random.default_rng(seed).choice(unique, size=int(len(unique) * fraction), replace=False)
    return np.isin(groups, held)


def r(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    header = pd.read_csv(args.data_dir / "x_train_final.csv", nrows=0).columns.tolist()
    features = translation_features(header)

    test = pd.read_csv(args.data_dir / "x_test_final.csv", usecols=["id", "source", "date", "clean_text", *features])
    teacher = pd.read_csv(args.teacher_dir / "test_targets.csv")
    test = test.merge(teacher[["id", *(f"proxy_{a}_v4_raw" for a in AXES)]], on="id", validate="one_to_one")
    test_language = test["source"].map(SOURCE_LANGUAGE).to_numpy()
    english_test = test[test_language == "en"].reset_index(drop=True)
    french_test = test[test_language == "fr"].reset_index(drop=True)

    train = pd.read_csv(args.data_dir / "x_train_final.csv", usecols=["id", "source", "clean_text", *features])
    train_language = train["source"].map(SOURCE_LANGUAGE).to_numpy()
    samples = {
        code: train[train_language == code].sample(n=min(args.student_rows, int((train_language == code).sum())), random_state=args.seed).reset_index(drop=True)
        for code in ("en", "fr")
    }
    del train

    held = group_holdout(english_test, args.seed)
    report: dict[str, object] = {"features": len(features), "english_holdout_rows": int(held.sum()), "axes": {}}
    output = teacher.copy()
    french_mask_output = output["source"].map(SOURCE_LANGUAGE).eq("fr").to_numpy()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))["reference"]

    for axis in AXES:
        target = f"proxy_{axis}_v4_raw"
        # ---- English rehearsal: bridge on non-held groups, student on English training speeches.
        bridge = new_bridge(args).fit(english_test.loc[~held, features], english_test.loc[~held, target])
        bridge_holdout = bridge.predict(english_test.loc[held, features])
        vectorizers, student = fit_student(samples["en"]["clean_text"].fillna("").tolist(), bridge.predict(samples["en"][features]))
        student_holdout = student_per_speech(vectorizers, student, english_test.loc[held].reset_index(drop=True))
        teacher_holdout = english_test.loc[held, target].to_numpy()
        z = lambda v: (v - v.mean()) / v.std()
        mix = 0.5 * z(bridge_holdout) + 0.5 * z(student_holdout)
        rehearsal = {
            "r_bridge_vs_teacher": r(bridge_holdout, teacher_holdout),
            "r_student_vs_teacher": r(student_holdout, teacher_holdout),
            "r_mix_vs_teacher": r(mix, teacher_holdout),
        }
        print(f"{axis} English rehearsal: {rehearsal}", flush=True)

        # ---- French production: bridge on all English test rows, student on French training speeches.
        bridge = new_bridge(args).fit(english_test[features], english_test[target])
        vectorizers, student = fit_student(samples["fr"]["clean_text"].fillna("").tolist(), bridge.predict(samples["fr"][features]))
        french_student = student_per_speech(vectorizers, student, french_test)
        french_teacher = french_test[target].to_numpy()
        combined = args.french_share * z(french_student) + (1 - args.french_share) * z(french_teacher)
        combined = combined * french_teacher.std() + french_teacher.mean()  # keep the teacher's French location/scale

        order = pd.Series(combined, index=french_test["id"]).reindex(output.loc[french_mask_output, "id"]).to_numpy()
        raw = output[target].to_numpy().copy()
        raw[french_mask_output] = order
        output[target] = raw
        output[f"proxy_{axis}_v4"] = calibrate_to_reference(raw, reference[axis]["mean"], reference[axis]["std"])
        report["axes"][axis] = {
            "english_rehearsal": rehearsal,
            "french_r_student_vs_teacher": r(french_student, french_teacher),
            "french_r_bridge_vs_teacher": r(bridge.predict(french_test[features]), french_teacher),
        }
        print(f"{axis} French: {report['axes'][axis]}", flush=True)

    output.to_csv(args.output_dir / "test_targets.csv", index=False)
    (args.output_dir / "student_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.output_dir / 'test_targets.csv'}", flush=True)


if __name__ == "__main__":
    main()
