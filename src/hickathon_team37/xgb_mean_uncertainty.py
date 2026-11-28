# Train model to predict mean valence / arousal
# with various other features as uncertainty
# in order to 'balance' negation effects

# Because we are training on langage statistics
# training / model is split per langage


import glob
import random

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb

# ----------------------------- config ---------------------------------
LANGUAGE = "fr"                          # hyperparameter: "fr" or "en"
FILES = sorted(glob.glob("../../data/pyarrow_cache/x_*_final.parquet"))
LABEL = "nrc_V_mean"
VAL_EVERY = 10                           # every 10th row group -> validation
CACHE_DIR = "xgb_cache"
SEED = 0

LANG_GROUPS = {
    "fr": ["assemblee", "senat"],
    "en": ["us_congress", "uk_commons"],
}
SOURCES = LANG_GROUPS[LANGUAGE]

PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "max_depth": 8,
    "eta": 0.05,
    "subsample": 0.8,            # note: sampling in ext-mem mode works best with
    "sampling_method": "gradient_based",   # gradient_based (GPU); ignored/uniform on CPU
    "colsample_bytree": 0.8,
    "nthread": -1,
    "seed": SEED,
}
NUM_BOOST_ROUND = 1000
EARLY_STOPPING = 30
MAX_BIN = 256


# ----------------------- user-defined weights --------------------------
def compute_sample_weight(df: pd.DataFrame) -> np.ndarray:
    """
    Per-sample training weight. Receives the batch BEFORE string columns are
    dropped, so any feature (source, date, ...) is available.
    Must return a 1D array of len(df).
    """

    nshort = 'A' if LABEL== 'nrc_A_mean' else "V"
    nlong = 'arousal' if LABEL== 'nrc_A_mean' else "valence"

    uncertainty = \
        0.5 / df[f'nrc_{nshort}_std'] + \
        df['ctx_lexical_emotional_magnitude_mean'] + \
        df[f'ctx_{nlong}_abs_adjacent_change'] + \
        df['ctx_emotional_first_last_gap'] + \
        df['ctx_negation_scope_hit_fraction'] + \
        df['ctx_negation_scope_positive_fraction'] + \
        df['ctx_negation_scope_negative_fraction'] + \
        df[f'ctx_negation_scope_{nlong}_mean'] + \
        df['negation_word_fraction']

    count = 9

    if nlong == 'valence':
        uncertainty += df['ctx_mixed_valence_local_fraction']
        count += 1

    weight =  count / uncertainty

    return weight


# ------------------------- schema / features ---------------------------
def numeric_feature_cols(path: str) -> list[str]:
    """Numeric/bool columns from the parquet schema (no data read), minus the label."""
    schema = pq.ParquetFile(path).schema_arrow
    return [
        f.name for f in schema
        if f.name != LABEL
        and (pa.types.is_integer(f.type) or pa.types.is_floating(f.type)
             or pa.types.is_boolean(f.type))
    ]


FEATURE_COLS = numeric_feature_cols(FILES[0])


# ------------------------------ iterator -------------------------------
class ParquetIter(xgb.DataIter):
    """Streams (file, row_group) units; each unit becomes one XGBoost batch."""

    def __init__(self, units, cache_prefix):
        self.units = units
        self._it = 0
        self._pf = {}                                   # cache open ParquetFile handles
        super().__init__(cache_prefix=cache_prefix)

    def _load(self, path, rg):
        pf = self._pf.setdefault(path, pq.ParquetFile(path))
        df = pf.read_row_group(rg).to_pandas()
        df = df[df["source"].isin(SOURCES) & df[LABEL].notna()]
        if df.empty:
            return None
        w = compute_sample_weight(df)                   # before dropping strings
        y = df[LABEL].to_numpy(dtype="float32")
        X = df.reindex(columns=FEATURE_COLS).astype("float32")
        return X, y, w

    def next(self, input_data) -> bool:
        # skip units that are empty after filtering
        while self._it < len(self.units):
            path, rg = self.units[self._it]
            self._it += 1
            out = self._load(path, rg)
            if out is not None:
                X, y, w = out
                input_data(data=X, label=y, weight=w)
                return True
        return False                                    # end of data

    def reset(self):
        self._it = 0


# ------------------------------- main ----------------------------------
def main():
    import os
    os.makedirs(CACHE_DIR, exist_ok=True)

    units = [(p, rg) for p in FILES for rg in range(pq.ParquetFile(p).num_row_groups)]
    random.Random(SEED).shuffle(units)
    val_units = units[::VAL_EVERY]
    train_units = [u for i, u in enumerate(units) if i % VAL_EVERY != 0]

    train_it = ParquetIter(train_units, f"{CACHE_DIR}/train")
    val_it = ParquetIter(val_units, f"{CACHE_DIR}/val")

    dtrain = xgb.ExtMemQuantileDMatrix(train_it, max_bin=MAX_BIN)
    dval = xgb.ExtMemQuantileDMatrix(val_it, max_bin=MAX_BIN, ref=dtrain)

    booster = xgb.train(
        PARAMS,
        dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=EARLY_STOPPING,
        verbose_eval=10,
    )
    booster.save_model(f"xgb_{LANGUAGE}_{LABEL}.json")
    print("best iteration:", booster.best_iteration, "val rmse:", booster.best_score)


if __name__ == "__main__":
    main()