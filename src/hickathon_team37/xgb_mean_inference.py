import numpy as np
import pandas as pd
import xgboost as xgb

# ----------------------------- config ---------------------------------
INPUT_CSV = "../../data/x_test_final.csv"
OUTPUT_CSV = "../../data/xgb_mean_uncertainty_pred.csv"
MODEL_DIR = "."
ID_COL = "id"
SOURCE_COL = "source"

# Fill in your two targets (the model files are xgb_{language}_{target}.json)
TARGETS = ["nrc_V_mean", "nrc_A_mean"]

LANG_GROUPS = {
    "fr": ["assemblee", "senat"],
    "en": ["us_congress", "uk_commons"],
}
SOURCE_TO_LANG = {s: lang for lang, srcs in LANG_GROUPS.items() for s in srcs}


# ----------------------------- models ----------------------------------
def load_models() -> dict:
    """Load every (language, target) booster. Returns {(lang, target): Booster}."""
    models = {}
    for lang in LANG_GROUPS:
        for target in TARGETS:
            booster = xgb.Booster()
            booster.load_model(f"{MODEL_DIR}/xgb_{lang}_{target}.json")
            models[(lang, target)] = booster
    return models


def predict_with(booster: xgb.Booster, df: pd.DataFrame, target: str) -> np.ndarray:
    """Predict for a subset of rows, using exactly the features the model was trained on."""
    df = df.drop(columns=[target], errors="ignore")       # never feed the model its own target
    feats = booster.feature_names                          # saved with the model at training time
    X = (
        df.reindex(columns=feats)                          # missing -> NaN, order matches training
          .apply(pd.to_numeric, errors="coerce")
          .astype("float32")
    )
    # use only the trees up to the best iteration if early stopping was used
    try:
        iteration_range = (0, booster.best_iteration + 1)
    except AttributeError:
        iteration_range = (0, 0)                           # all trees
    return booster.predict(xgb.DMatrix(X), iteration_range=iteration_range)


# ------------------------------- main ----------------------------------
def main():
    df = pd.read_csv(INPUT_CSV)
    models = load_models()

    lang = df[SOURCE_COL].map(SOURCE_TO_LANG)
    unknown = df.loc[lang.isna(), SOURCE_COL].unique()
    if len(unknown):
        print(f"WARNING: no model for sources {list(unknown)}; their predictions will be NaN")

    out = pd.DataFrame({ID_COL: df[ID_COL]})               # preserves input order
    for target in TARGETS:
        preds = np.full(len(df), np.nan, dtype="float32")
        for language in LANG_GROUPS:
            mask = (lang == language).to_numpy()
            if mask.any():
                preds[mask] = predict_with(models[(language, target)], df[mask], target)
        out[f"pred_{target}"] = preds

    out.to_csv(OUTPUT_CSV, index=False)                    # single header line
    print(f"wrote {len(out)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()