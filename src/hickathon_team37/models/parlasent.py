"""v8 valence: a component stack weighted on human parliamentary sentiment (ParlaSent).

EmoBank misjudged valence weighting for this domain: it gave the lexicon zero
weight, yet the lexicon-heavy v3 won on the leaderboard. ParlaSent (Mochtak,
Rupnik & Ljubešić 2023, CC-BY-SA-4.0) gives UK Parliament sentences 6-level
human sentiment labels, mapped to an ordinal 0..5 valence scale. Its rankings
of our valence versions agree with the leaderboard where both are known.

Method:
1. Score every ParlaSent sentence with each valence component, exactly as the
   pipeline scores competition text (:class:`ComponentScorer`).
2. Train an in-domain word+char TF-IDF Ridge on ParlaSent sentences. Its
   out-of-fold predictions are one more component.
3. Fit a non-negative linear model on the standardised components (v3 recipe,
   v7 teacher, in-domain TF-IDF) against the labels. A fit on the training pool,
   scored on the random test file, is the held-out check. The production
   weights use both files.
4. Apply the weights to the test speeches' standardised components.
   - English: the in-domain TF-IDF is applied per sentence and word-weighted.
   - French: it comes through a LightGBM bridge from the organizers'
     translation-side features, trained on English speeches.
5. Rescale to the EmoBank dev reference.

Stage ``parlasent`` writes ``test_targets.csv`` (``proxy_valence_v8_raw``,
``proxy_valence_v8``) and ``parlasent_report.json``. No number here comes from
leaderboard scores.
"""

from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_predict

from hickathon_team37.config import PipelineConfig
from hickathon_team37.data import competition_columns, is_french, load_columns, load_emobank, load_parlasent, load_template
from hickathon_team37.features import lexicon as sl
from hickathon_team37.features import portable as pf
from hickathon_team37.features.punctuation import map_columns_to_reference, punctuation_frame
from hickathon_team37.metrics import apply_affine, calibrate_to_reference, fit_affine_calibration, pearson, standardise
from hickathon_team37.models import v3_recipe
from hickathon_team37.models.blend import COMPONENTS as BLEND_COMPONENTS
from hickathon_team37.models.blend import apply_blend
from hickathon_team37.models.embeddings import AlignedEmbeddings, SifEmbedder
from hickathon_team37.models.emobank_proxy import build_embedding_model
from hickathon_team37.models.tfidf_bridge import LGBM_THREADS, translation_features
from hickathon_team37.text import explode_sentences, weighted_by_row

# Composite versions only, with non-negative weights. Mixing a composite with its own
# parts (e.g. the v3 recipe and the sentence lexicon inside it) gave large opposite-sign
# weights that did not transfer from sentences to speeches.
COMPONENTS = ("v3_recipe", "teacher", "indomain")
INDOMAIN_ALPHA = 3.0
EMBEDDING_ALPHA = 10.0
N_FOLDS = 5
FRENCH_BRIDGE_PARAMS = {
    "n_estimators": 1500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}


def indomain_vectorizers() -> list[TfidfVectorizer]:
    return [
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=60_000),
    ]


def tfidf_matrix(vectorizers: list[TfidfVectorizer], texts: list[str], fit: bool = False) -> sparse.csr_matrix:
    return sparse.hstack([v.fit_transform(texts) if fit else v.transform(texts) for v in vectorizers]).tocsr()


class ComponentScorer:
    """Scores English sentences with every valence component, the way the pipeline scores speeches."""

    def __init__(self, cfg: PipelineConfig) -> None:
        pf.set_lexicon(pf.load_lexicon(cfg.lexicon_dir))
        sl.init_worker(str(cfg.lexicon_dir))
        self.embeddings = AlignedEmbeddings.load(cfg.stage_dir("embeddings"))
        emobank = load_emobank(cfg.emobank_path)
        train, dev = emobank[emobank["split"] == "train"], emobank[emobank["split"] == "dev"]
        # The embedding Ridge is refitted here, with a stronger penalty than emobank_proxy's
        # (alpha 10 vs 1), because the stored one belonged to an earlier embedding run when v8
        # was built. Kept as is to reproduce the submission.
        self.embedding = build_embedding_model(
            self.embeddings.embed_english(train["text"]).astype(np.float64), train["valence"].to_numpy(), EMBEDDING_ALPHA
        )
        dev_pred = self.embedding.predict(self.embeddings.embed_english(dev["text"]).astype(np.float64))
        self.embedding_cal = fit_affine_calibration(dev_pred, dev["valence"].to_numpy())

        proxy_dir = cfg.stage_dir("emobank_proxy")
        self.tfidf = joblib.load(proxy_dir / "tfidf_valence.joblib")
        calibration = json.loads((proxy_dir / "calibration.json").read_text(encoding="utf-8"))
        self.reference = calibration["reference"]["valence"]
        self.tfidf_cal = calibration["calibration"]["valence"]["tfidf"]
        portable_dir = cfg.stage_dir("portable_models")
        self.portable = joblib.load(portable_dir / "models.joblib")["valence"]
        self.features = json.loads((portable_dir / "features.json").read_text())["features"]
        self.blend = json.loads((cfg.stage_dir("blend") / "blend_report.json").read_text())["axes"]["valence"]
        self.sif = SifEmbedder(self.embeddings)
        self.teacher = joblib.load(cfg.stage_dir("teacher") / "teacher.joblib")

    def score(self, texts: list[str]) -> pd.DataFrame:
        """Every valence component (raw scale) for each sentence; ``v3_recipe`` and ``teacher`` are the stacked ones."""
        portable = pf.compute_frame(pd.Series(texts))
        embedded = self.embeddings.embed_english(pd.Series(texts)).astype(np.float64)
        lexicon = pd.DataFrame([sl.build_row(i, "uk_commons", text) for i, text in enumerate(texts)])
        portable_x = portable[self.features].to_numpy(dtype=np.float64)
        out = pd.DataFrame(
            {
                "nrc_mean": portable["nrc_V_mean"].to_numpy(),
                "portable_lgbm": self.portable["lgbm"].predict(portable_x),
                "portable_ridge": self.portable["ridge"].predict(portable_x),
                "tfidf": self.tfidf.predict(texts),
                "embedding": self.embedding.predict(embedded),
                "lex_sentv2": lexicon["proxy_valence_v2"].fillna(0.5).to_numpy(),
            }
        )
        # The v6 blend, for the report.
        blend_inputs = pd.DataFrame(
            {
                "lexicon_valence": out["nrc_mean"],
                "portable_lgbm_valence": out["portable_lgbm"],
                "portable_ridge_valence": out["portable_ridge"],
                "embedding_valence": out["embedding"],
                "tfidf_valence": out["tfidf"],
            }
        )
        out["blend"] = apply_blend(blend_inputs, list(BLEND_COMPONENTS), "valence", self.blend)
        v3_inputs = pd.DataFrame(
            {
                "proxy_valence_v2": out["lex_sentv2"],
                "sent_coverage": lexicon["sent_coverage"].fillna(0.0).to_numpy(),
                "emo_emb_valence_cal": apply_affine(out["embedding"].to_numpy(), *self.embedding_cal),
                "emo_tfidf_valence_cal": apply_affine(out["tfidf"].to_numpy(), self.tfidf_cal["slope"], self.tfidf_cal["intercept"]),
            }
        )
        out["v3_recipe"] = v3_recipe.blend_axis(v3_inputs, "valence", v3_recipe.V3_WEIGHTS, self.reference).to_numpy()
        # All ParlaSent sentences form one group for the punctuation mapping.
        punct = map_columns_to_reference(punctuation_frame(texts).to_numpy(), np.zeros(len(texts)), self.teacher.punct_reference)
        transfer = portable[pf.TRANSFER_COLUMNS].to_numpy(dtype=np.float64)
        out["teacher"] = self.teacher.predict(texts, transfer, punct, self.sif.embed(texts, "en"))["valence"]
        return out


# --------------------------------------------------------------------------- stack weights


def fit_stack(scored: dict[str, pd.DataFrame], texts: dict[str, list[str]], labels: dict[str, np.ndarray]):
    """Held-out check, then production weights and in-domain model fitted on both ParlaSent files.

    Returns ``(report, weights_model, indomain_model, vectorizers)``.
    """
    # Held-out check: fit on the training pool, score the random test file.
    vectorizers = indomain_vectorizers()
    X_pool = tfidf_matrix(vectorizers, texts["train_pool"], fit=True)
    X_random = tfidf_matrix(vectorizers, texts["test_random"])
    scored["train_pool"]["indomain"] = cross_val_predict(Ridge(alpha=INDOMAIN_ALPHA), X_pool, labels["train_pool"], cv=N_FOLDS)
    scored["test_random"]["indomain"] = Ridge(alpha=INDOMAIN_ALPHA).fit(X_pool, labels["train_pool"]).predict(X_random)
    check = LinearRegression(positive=True).fit(standardise(scored["train_pool"][list(COMPONENTS)]), labels["train_pool"])
    held_out = check.predict(standardise(scored["test_random"][list(COMPONENTS)]))
    report: dict[str, object] = {
        "held_out_r_random_test": {
            "v8_stack": pearson(held_out, labels["test_random"]),
            **{name: pearson(scored["test_random"][name].to_numpy(), labels["test_random"]) for name in ("v3_recipe", "teacher", "blend")},
        }
    }
    print(f"  held-out r (fit on train pool, scored on random test): {report['held_out_r_random_test']}", flush=True)

    # Production: both files; the in-domain component enters the weight fit out-of-fold.
    all_texts = texts["train_pool"] + texts["test_random"]
    all_labels = np.concatenate([labels["train_pool"], labels["test_random"]])
    vectorizers = indomain_vectorizers()
    X_all = tfidf_matrix(vectorizers, all_texts, fit=True)
    indomain_model = Ridge(alpha=INDOMAIN_ALPHA).fit(X_all, all_labels)
    stacked = pd.concat([scored["train_pool"], scored["test_random"]], ignore_index=True)
    stacked["indomain"] = cross_val_predict(Ridge(alpha=INDOMAIN_ALPHA), X_all, all_labels, cv=N_FOLDS)
    weights_model = LinearRegression(positive=True).fit(standardise(stacked[list(COMPONENTS)]), all_labels)
    report["weights"] = dict(zip(COMPONENTS, map(float, weights_model.coef_)))
    print(f"  production weights: { {k: round(v, 3) for k, v in report['weights'].items()} }", flush=True)
    return report, weights_model, indomain_model, vectorizers


# --------------------------------------------------------------------------- test speeches


def indomain_on_speeches(
    speeches: pd.DataFrame, bridge_features: list[str], indomain_model: Ridge, vectorizers: list[TfidfVectorizer], seed: int
) -> np.ndarray:
    """In-domain TF-IDF per speech: English sentences word-weighted, French through a bridge."""
    french = is_french(speeches["source"])
    sentences = explode_sentences(speeches[["source", "clean_text"]]).reset_index(drop=True)
    english_sentences = sentences[~is_french(sentences["source"])].reset_index(drop=True)
    english_scores = indomain_model.predict(tfidf_matrix(vectorizers, english_sentences["clean_text"].tolist()))
    per_speech = weighted_by_row(english_sentences, pd.DataFrame({"s": english_scores}), len(speeches))["s"].to_numpy()
    english_rows = ~french & np.isfinite(per_speech)
    indomain = np.where(english_rows, per_speech, np.nan)
    bridge = lgb.LGBMRegressor(**FRENCH_BRIDGE_PARAMS, n_jobs=LGBM_THREADS, random_state=seed, verbose=-1)
    bridge.fit(speeches.loc[english_rows, bridge_features], indomain[english_rows])
    missing = ~np.isfinite(indomain)
    indomain[missing] = bridge.predict(speeches.loc[missing, bridge_features])
    return indomain


def run(cfg: PipelineConfig) -> None:
    """Stage ``parlasent``."""
    output_dir = cfg.stage_dir("parlasent")
    parlasent = load_parlasent(cfg.parlasent_dir)
    scorer = ComponentScorer(cfg)
    texts = {name: frame["sentence"].astype(str).tolist() for name, frame in parlasent.items()}
    labels = {name: frame["y"].to_numpy(dtype=np.float64) for name, frame in parlasent.items()}
    scored = {name: scorer.score(items) for name, items in texts.items()}
    report, weights_model, indomain_model, vectorizers = fit_stack(scored, texts, labels)

    ids = load_template(cfg)["id"].to_numpy()
    bridge_features = translation_features(competition_columns(cfg, "test"))
    speeches = (
        load_columns(cfg, "test", ["id", "source", "clean_text", *bridge_features]).set_index("id").reindex(ids).reset_index()
    )

    def aligned(path, columns: list[str]) -> pd.DataFrame:
        return pd.read_csv(path, usecols=["id", *columns]).set_index("id").reindex(ids).reset_index(drop=True)

    proxy_dir = cfg.stage_dir("emobank_proxy")
    components = pd.DataFrame(
        {
            "v3_recipe": v3_recipe.build(ids, cfg.stage_dir("sentence_lexicon") / sl.OUTPUT_FILE, proxy_dir)
            .set_index("id")
            .reindex(ids)["proxy_valence_v3"]
            .to_numpy(),
            "teacher": aligned(cfg.stage_dir("teacher") / "test_targets.csv", ["proxy_valence_v4_raw"])["proxy_valence_v4_raw"].to_numpy(),
            "indomain": indomain_on_speeches(speeches, bridge_features, indomain_model, vectorizers, cfg.seed),
        }
    )
    if components.isna().any(axis=None):
        raise ValueError(f"missing component values: {components.isna().sum().to_dict()}")

    raw = standardise(components[list(COMPONENTS)]) @ weights_model.coef_
    reference = json.loads((proxy_dir / "calibration.json").read_text(encoding="utf-8"))["reference"]["valence"]
    output = pd.DataFrame({"id": ids, "source": speeches["source"].to_numpy()})
    output["proxy_valence_v8_raw"] = raw
    output["proxy_valence_v8"] = calibrate_to_reference(raw, reference["mean"], reference["std"])
    output.to_csv(output_dir / "test_targets.csv", index=False)
    report["test_r_with_components"] = {name: pearson(raw, components[name].to_numpy()) for name in COMPONENTS}
    (output_dir / "parlasent_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  r(v8 valence, component) on test: { {k: round(v, 3) for k, v in report['test_r_with_components'].items()} }", flush=True)
