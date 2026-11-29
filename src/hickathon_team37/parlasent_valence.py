"""v8 valence: component stack weighted on human parliamentary sentiment (ParlaSent).

EmoBank misjudged valence weighting for this domain: it gave the lexicon zero
weight, yet the lexicon-heavy v3 won on the leaderboard. ParlaSent (Mochtak et
al. 2023, CC-BY-SA-4.0) provides UK Parliament sentences with 6-level human
sentiment labels, mapped here to an ordinal 0..5 valence scale. Its rankings of
our valence versions agree with the leaderboard where both are known.

Method:
1. Score every ParlaSent English sentence with each valence component, exactly
   as the pipeline scores competition text.
2. Train an in-domain word+char TF-IDF Ridge on ParlaSent sentences. Its
   out-of-fold predictions are one more component.
3. Fit a non-negative linear model on the standardised components (v3 recipe,
   v7 teacher, in-domain TF-IDF) against the labels. The
   training pool is used for the held-out check on the random test file; the
   production weights use both files.
4. Apply the weights to the test speeches' standardised components.
   - English: the in-domain TF-IDF is applied per sentence and word-weighted.
   - French: it comes through a LightGBM bridge from the organizers'
     translation-side features, trained on English rows.
5. Rescale to the EmoBank dev reference.

Arousal is left to ``final_submission`` (v6 arousal). No number here comes from
leaderboard scores.
"""

from __future__ import annotations

import argparse
import json
import types
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_predict

from hickathon_team37 import portable_features as pf
from hickathon_team37 import sentence_lexicon as sl
from hickathon_team37.blend_targets import apply_blend
from hickathon_team37.chunk_scores import explode_sentences, weighted_by_row
from hickathon_team37.embeddings import SOURCE_LANGUAGE, embed_documents
from hickathon_team37.emobank_proxy import build_embedding_model, load_aligned_models, load_emobank
from hickathon_team37.emobank_teacher import SifEmbedder, Teacher, map_to_reference, punctuation_frame
from hickathon_team37.metrics import apply_affine, calibrate_to_reference, fit_affine_calibration
from hickathon_team37.tfidf_bridge import translation_features
from hickathon_team37.v3_recipe import V3_WEIGHTS, blend_axis
from hickathon_team37.v3_recipe import build as build_v3

ORDINAL = {"Negative": 0, "M_Negative": 1, "N_Neutral": 2, "P_Neutral": 3, "M_Positive": 4, "Positive": 5}
# Composite versions only, with non-negative weights. Mixing a composite with its own
# parts (e.g. the v3 recipe and the sentence lexicon inside it) gave large opposite-sign
# weights that did not transfer from sentences to speeches.
COMPONENTS = ("v3_recipe", "teacher", "indomain")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--lexicon-dir", type=Path, default=Path("data/lexicons"))
    parser.add_argument("--parlasent-dir", type=Path, default=Path("data/parlasent"))
    parser.add_argument("--emobank-path", type=Path, default=Path("data/emobank/emobank.csv"))
    parser.add_argument("--embeddings-dir", type=Path, default=Path("outputs/embeddings_w2v"))
    parser.add_argument("--emobank-dir", type=Path, default=Path("outputs/emobank_w2v"))
    parser.add_argument("--portable-dir", type=Path, default=Path("outputs/emobank_portable"))
    parser.add_argument("--blend-dir", type=Path, default=Path("outputs/targets_v6"))
    parser.add_argument("--teacher-dir", type=Path, default=Path("outputs/targets_v7"))
    parser.add_argument("--chunk-dir", type=Path, default=Path("outputs/chunk_scores"))
    parser.add_argument("--bridge-dir", type=Path, default=Path("outputs/tfidf_bridge"))
    parser.add_argument("--v3-lexicon", type=Path, default=Path("outputs/components/sentence_lexicon_test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/targets_v8"))
    parser.add_argument("--nthread", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_parlasent(directory: Path) -> dict[str, pd.DataFrame]:
    train = pd.read_json(directory / "ParlaSent_EN.jsonl", lines=True)
    train["y"] = train["reconciliation"].map(ORDINAL)
    test = pd.read_json(directory / "ParlaSent_EN_test.jsonl", lines=True)
    test["y"] = test["annotator1"].map(ORDINAL)
    return {"train_pool": train.dropna(subset=["y"]).reset_index(drop=True), "test_random": test.dropna(subset=["y"]).reset_index(drop=True)}


def indomain_vectorizers() -> list[TfidfVectorizer]:
    return [
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=60_000),
    ]


class ComponentScorer:
    """Scores English sentences with every valence component, as the pipeline does."""

    def __init__(self, args: argparse.Namespace) -> None:
        pf.set_lexicon(pf.load_lexicon(args.lexicon_dir))
        sl.init_worker(str(args.lexicon_dir))
        french, self.english, self.rotation, self.dim = load_aligned_models(args.embeddings_dir)
        emobank = load_emobank(args.emobank_path)
        train, dev = emobank[emobank["split"] == "train"], emobank[emobank["split"] == "dev"]
        # The EmoBank embedding Ridge is refitted on the current word2vec vectors (the
        # stored one belongs to an earlier, overwritten embedding run).
        self.embedding = build_embedding_model(
            embed_documents(train["text"], self.english, self.rotation, self.dim).astype(np.float64),
            train["valence"].to_numpy(),
            types.SimpleNamespace(ridge_alpha=10.0),
        )
        dev_pred = self.embedding.predict(embed_documents(dev["text"], self.english, self.rotation, self.dim).astype(np.float64))
        self.embedding_cal = fit_affine_calibration(dev_pred, dev["valence"].to_numpy())
        self.tfidf = joblib.load(args.emobank_dir / "tfidf_valence.joblib")
        calibration = json.loads((args.emobank_dir / "calibration.json").read_text(encoding="utf-8"))
        self.reference = calibration["reference"]["valence"]
        self.tfidf_cal = calibration["calibration"]["valence"]["tfidf"]
        self.portable = joblib.load(args.portable_dir / "models.joblib")["valence"]
        self.features = json.loads((args.portable_dir / "features.json").read_text())["features"]
        self.blend = json.loads((args.blend_dir / "blend_report.json").read_text())["axes"]["valence"]
        self.sif = SifEmbedder(french, self.english, self.rotation)
        fit = emobank[emobank["split"].isin(["train", "dev"])].reset_index(drop=True)
        self.emobank_punct = punctuation_frame(fit["text"].tolist()).to_numpy()
        self.teacher = Teacher(self.sif, args.seed)
        self.teacher.fit(
            fit["text"].tolist(),
            pf.compute_frame(fit["text"])[pf.TRANSFER_COLUMNS].to_numpy(dtype=np.float64),
            self.emobank_punct,
            self.sif.embed(fit["text"].tolist(), "en"),
            {axis: fit[axis].to_numpy() for axis in ("valence", "arousal")},
        )

    def score(self, texts: list[str]) -> pd.DataFrame:
        portable = pf.compute_frame(pd.Series(texts))
        embedded = embed_documents(pd.Series(texts), self.english, self.rotation, self.dim).astype(np.float64)
        lexicon = pd.DataFrame([sl.build_row(i, "uk_commons", text) for i, text in enumerate(texts)])
        out = pd.DataFrame(
            {
                "nrc_mean": portable["nrc_V_mean"].to_numpy(),
                "portable_lgbm": self.portable["lgbm"].predict(portable[self.features].to_numpy(dtype=np.float64)),
                "portable_ridge": self.portable["ridge"].predict(portable[self.features].to_numpy(dtype=np.float64)),
                "tfidf": self.tfidf.predict(texts),
                "embedding": self.embedding.predict(embedded),
                "lex_sentv2": lexicon["proxy_valence_v2"].fillna(0.5).to_numpy(),
            }
        )
        frame = pd.DataFrame(
            {
                "lexicon_valence": out["nrc_mean"],
                "portable_lgbm_valence": out["portable_lgbm"],
                "portable_ridge_valence": out["portable_ridge"],
                "embedding_valence": out["embedding"],
                "tfidf_valence": out["tfidf"],
            }
        )
        out["blend"] = apply_blend(frame, ["lexicon", "portable_ridge", "portable_lgbm", "embedding", "tfidf"], "valence", self.blend)
        v3 = pd.DataFrame(
            {
                "proxy_valence_v2": out["lex_sentv2"],
                "sent_coverage": lexicon["sent_coverage"].fillna(0.0).to_numpy(),
                "emo_emb_valence_cal": apply_affine(out["embedding"].to_numpy(), *self.embedding_cal),
                "emo_tfidf_valence_cal": apply_affine(out["tfidf"].to_numpy(), self.tfidf_cal["slope"], self.tfidf_cal["intercept"]),
            }
        )
        out["v3_recipe"] = blend_axis(v3, "valence", argparse.Namespace(**V3_WEIGHTS), self.reference).to_numpy()
        punct = np.column_stack(
            [map_to_reference(column, np.zeros(len(texts)), self.emobank_punct[:, k]) for k, column in enumerate(punctuation_frame(texts).to_numpy().T)]
        )
        out["teacher"] = self.teacher.predict(texts, portable[pf.TRANSFER_COLUMNS].to_numpy(dtype=np.float64), punct, self.sif.embed(texts, "en"))["valence"]
        return out


def standardise(frame: pd.DataFrame) -> np.ndarray:
    values = frame.to_numpy(dtype=np.float64)
    return (values - values.mean(axis=0)) / values.std(axis=0)


def r(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parlasent = load_parlasent(args.parlasent_dir)
    scorer = ComponentScorer(args)
    scored = {name: scorer.score(frame["sentence"].astype(str).tolist()) for name, frame in parlasent.items()}

    # ---- in-domain TF-IDF: OOF on each file, and the held-out check (train pool -> random test)
    texts = {name: frame["sentence"].astype(str).tolist() for name, frame in parlasent.items()}
    labels = {name: frame["y"].to_numpy(dtype=np.float64) for name, frame in parlasent.items()}

    def tfidf_matrix(vectorizers, items, fit=False):
        return sparse.hstack([v.fit_transform(items) if fit else v.transform(items) for v in vectorizers]).tocsr()

    vectorizers = indomain_vectorizers()
    X_pool = tfidf_matrix(vectorizers, texts["train_pool"], fit=True)
    X_random = tfidf_matrix(vectorizers, texts["test_random"])
    scored["train_pool"]["indomain"] = cross_val_predict(Ridge(alpha=3.0), X_pool, labels["train_pool"], cv=5)
    scored["test_random"]["indomain"] = Ridge(alpha=3.0).fit(X_pool, labels["train_pool"]).predict(X_random)

    check = LinearRegression(positive=True).fit(standardise(scored["train_pool"][list(COMPONENTS)]), labels["train_pool"])
    held_out = check.predict(standardise(scored["test_random"][list(COMPONENTS)]))
    report: dict[str, object] = {
        "held_out_r_random_test": {
            "v8_stack": r(held_out, labels["test_random"]),
            **{name: r(scored["test_random"][name].to_numpy(), labels["test_random"]) for name in ("v3_recipe", "teacher", "blend")},
        }
    }
    print(f"held-out (fit on train pool, scored on random test): {report['held_out_r_random_test']}", flush=True)

    # ---- production weights: both files, in-domain TF-IDF OOF over both
    all_texts = texts["train_pool"] + texts["test_random"]
    all_labels = np.concatenate([labels["train_pool"], labels["test_random"]])
    vectorizers = indomain_vectorizers()
    X_all = tfidf_matrix(vectorizers, all_texts, fit=True)
    indomain_model = Ridge(alpha=3.0).fit(X_all, all_labels)
    stacked = pd.concat([scored["train_pool"], scored["test_random"]], ignore_index=True)
    stacked["indomain"] = cross_val_predict(Ridge(alpha=3.0), X_all, all_labels, cv=5)
    weights_model = LinearRegression(positive=True).fit(standardise(stacked[list(COMPONENTS)]), all_labels)
    report["weights"] = dict(zip(COMPONENTS, map(float, weights_model.coef_)))
    print(f"production weights: { {k: round(v, 3) for k, v in report['weights'].items()} }", flush=True)

    # ---- test speeches: gather components
    ids = pd.read_csv(args.data_dir / "y_test_zero.csv", usecols=["id"])["id"].to_numpy()
    header = pd.read_csv(args.data_dir / "x_test_final.csv", nrows=0).columns.tolist()
    bridge_features = translation_features(header)
    speeches = pd.read_csv(args.data_dir / "x_test_final.csv", usecols=["id", "source", "clean_text", *bridge_features]).set_index("id").reindex(ids).reset_index()
    french = speeches["source"].map(SOURCE_LANGUAGE).eq("fr").to_numpy()

    def aligned(path: Path, columns: list[str]) -> pd.DataFrame:
        return pd.read_csv(path, usecols=["id", *columns]).set_index("id").reindex(ids).reset_index(drop=True)

    portable = aligned(args.portable_dir / "test_pred.csv", ["lexicon_valence", "portable_lgbm_valence"])
    chunks = aligned(args.chunk_dir / "test_pred.csv", ["emo_emb_valence", "emo_tfidf_valence"])
    bridge = aligned(args.bridge_dir / "test_pred.csv", ["tfidf_bridge_valence"])
    lexicon = aligned(args.v3_lexicon, ["proxy_valence_v2"])
    components = pd.DataFrame(
        {
            "v3_recipe": build_v3(ids, args.v3_lexicon, args.emobank_dir).set_index("id").reindex(ids)["proxy_valence_v3"].to_numpy(),
            "teacher": aligned(args.teacher_dir / "test_targets.csv", ["proxy_valence_v4_raw"])["proxy_valence_v4_raw"].to_numpy(),
            "blend": aligned(args.blend_dir / "test_targets.csv", ["proxy_valence_v4_raw"])["proxy_valence_v4_raw"].to_numpy(),
            "portable_lgbm": portable["portable_lgbm_valence"].to_numpy(),
            "embedding": chunks["emo_emb_valence"].to_numpy(),
            "lex_sentv2": lexicon["proxy_valence_v2"].to_numpy(),
            "nrc_mean": portable["lexicon_valence"].to_numpy(),
            "tfidf": np.where(french, bridge["tfidf_bridge_valence"].to_numpy(), chunks["emo_tfidf_valence"].to_numpy()),
        }
    )

    # In-domain TF-IDF: English per sentence, word-weighted; French through a bridge.
    sentences = explode_sentences(speeches[["source", "clean_text"]]).reset_index(drop=True)
    english_sentences = sentences[sentences["source"].map(SOURCE_LANGUAGE).eq("en")].reset_index(drop=True)
    english_scores = indomain_model.predict(tfidf_matrix(vectorizers, english_sentences["clean_text"].tolist()))
    per_speech = weighted_by_row(english_sentences, pd.DataFrame({"s": english_scores}), len(speeches))["s"].to_numpy()
    english_rows = ~french & np.isfinite(per_speech)
    indomain = np.where(english_rows, per_speech, np.nan)
    bridge_model = lgb.LGBMRegressor(
        n_estimators=1500, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, n_jobs=args.nthread, random_state=args.seed, verbose=-1,
    ).fit(speeches.loc[english_rows, bridge_features], indomain[english_rows])
    missing = ~np.isfinite(indomain)
    indomain[missing] = bridge_model.predict(speeches.loc[missing, bridge_features])
    components["indomain"] = indomain
    if components.isna().any(axis=None):
        raise ValueError(f"missing component values: {components.isna().sum().to_dict()}")

    raw = standardise(components[list(COMPONENTS)]) @ weights_model.coef_
    reference = json.loads((args.emobank_dir / "calibration.json").read_text(encoding="utf-8"))["reference"]["valence"]
    output = pd.DataFrame({"id": ids, "source": speeches["source"].to_numpy()})
    output["proxy_valence_v8_raw"] = raw
    output["proxy_valence_v8"] = calibrate_to_reference(raw, reference["mean"], reference["std"])
    output.to_csv(args.output_dir / "test_targets.csv", index=False)
    report["test_r_with_components"] = {name: r(raw, components[name].to_numpy()) for name in COMPONENTS}
    (args.output_dir / "parlasent_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["test_r_with_components"], indent=2), flush=True)
    print(f"wrote {args.output_dir / 'test_targets.csv'}", flush=True)


if __name__ == "__main__":
    main()
