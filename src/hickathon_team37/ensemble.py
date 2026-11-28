from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import nnls
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
import xgboost as xgb
import lightgbm as lgb

from hickathon_team37.hybrid_targets import V3_TARGET_COLUMNS
from hickathon_team37.lexicon_targets import SOURCE_LANGUAGE
from hickathon_team37.metrics import (
    calibrate_to_reference,
    ccc,
    fit_affine_calibration,
    apply_affine,
    regression_metrics,
)
from hickathon_team37.train_xgb import (
    AXIS_BY_TARGET,
    SUBMISSION_TARGETS,
    TARGET_COLUMNS_BY_VERSION,
    base_feature_columns,
    chunk_feature_columns,
    emo_feature_columns,
    load_split,
    validate_sample_ids,
    validate_submission,
    load_reference,
    load_embedding_features,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ensemble models for CCC maximization.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--targets-dir", type=Path, default=Path("outputs/targets_v3"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ensemble"))
    parser.add_argument("--embeddings-dir", type=Path, default=Path("outputs/embeddings"))
    parser.add_argument("--calibration-json", type=Path, default=Path("outputs/emobank/calibration.json"))
    parser.add_argument("--target-version", default="v3")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nthread", type=int, default=8)
    
    # TF-IDF params (reduced for memory)
    parser.add_argument("--word-max-features", type=int, default=20000)
    parser.add_argument("--char-max-features", type=int, default=20000)
    parser.add_argument("--min-df", type=int, default=10)
    
    # Blending
    parser.add_argument("--direct-weight", type=float, default=0.0, help="Weight for direct proxy labels")
    
    # Model enablement
    parser.add_argument("--skip-ridge", action="store_true")
    parser.add_argument("--skip-lgbm", action="store_true")
    parser.add_argument("--skip-xgb", action="store_true")

    # Artifact decoupling
    parser.add_argument("--save-artifacts", action="store_true")
    parser.add_argument("--load-artifacts", action="store_true")
    
    return parser.parse_args()

def build_text_matrices(train_text: pd.Series, test_text: pd.Series, args: argparse.Namespace):
    artifact_dir = args.output_dir / "artifacts"
    if args.load_artifacts:
        tfidf_train_path = artifact_dir / "tfidf_train.npz"
        tfidf_test_path = artifact_dir / "tfidf_test.npz"
        if tfidf_train_path.exists() and tfidf_test_path.exists():
            logger.info("Loading TF-IDF matrices from artifacts...")
            X_train = sparse.load_npz(tfidf_train_path)
            X_test = sparse.load_npz(tfidf_test_path)
            return X_train, X_test

    logger.info("Building TF-IDF matrices (memory-optimized)...")
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=args.word_max_features,
        min_df=args.min_df,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        dtype=np.float32
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=args.char_max_features,
        min_df=args.min_df,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        dtype=np.float32
    )
    
    X_word_train = word_vec.fit_transform(train_text)
    X_word_test = word_vec.transform(test_text)
    logger.info(f"Word TF-IDF: {X_word_train.shape[1]} features")
    
    X_char_train = char_vec.fit_transform(train_text)
    X_char_test = char_vec.transform(test_text)
    logger.info(f"Char TF-IDF: {X_char_train.shape[1]} features")
    
    X_train = sparse.hstack([X_word_train, X_char_train]).tocsr()
    X_test = sparse.hstack([X_word_test, X_char_test]).tocsr()
    
    del X_word_train, X_word_test, X_char_train, X_char_test
    gc.collect()
    
    if args.save_artifacts:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(artifact_dir / "tfidf_train.npz", X_train)
        sparse.save_npz(artifact_dir / "tfidf_test.npz", X_test)
        joblib.dump(word_vec, artifact_dir / "word_vec.joblib")
        joblib.dump(char_vec, artifact_dir / "char_vec.joblib")

    logger.info(f"Total Text features: {X_train.shape[1]}")
    return X_train, X_test

def fit_predict_ridge(X_train, y_train, X_test, val_idx, args):
    model = Ridge(alpha=1.0, solver="lsqr", random_state=args.seed)
    X_tr = X_train[~val_idx]
    y_tr = y_train[~val_idx]
    X_val = X_train[val_idx]
    
    model.fit(X_tr, y_tr)
    oof = model.predict(X_val)
    
    # Refit on all train data for test prediction
    model.fit(X_train, y_train)
    test_pred = model.predict(X_test)
    
    del X_tr, y_tr, X_val
    return oof, test_pred

def fit_predict_lgbm(X_train, y_train, X_test, val_idx, args):
    X_tr = X_train[~val_idx]
    y_tr = y_train[~val_idx]
    X_val = X_train[val_idx]
    y_val = y_train[val_idx]
    
    model = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=63,
        linear_tree=True,
        n_jobs=args.nthread,
        random_state=args.seed,
        importance_type="gain",
        verbose=-1
    )
    
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
    )
    
    oof = model.predict(X_val)
    test_pred = model.predict(X_test)
    
    del X_tr, y_tr, X_val, y_val
    return oof, test_pred

def fit_predict_xgb(X_train, y_train, X_test, val_idx, args):
    X_tr = X_train[~val_idx]
    y_tr = y_train[~val_idx]
    X_val = X_train[val_idx]
    y_val = y_train[val_idx]
    
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    dval = xgb.DMatrix(X_val, label=y_val)
    dtest = xgb.DMatrix(X_test)
    
    params = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "max_depth": 7,
        "eta": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "nthread": args.nthread,
        "seed": args.seed,
        "verbosity": 0
    }
    
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        evals=[(dval, "val")],
        early_stopping_rounds=100,
        verbose_eval=False
    )
    
    oof = model.predict(dval)
    test_pred = model.predict(dtest)
    
    del dtrain, dval, dtest, X_tr, y_tr, X_val, y_val
    return oof, test_pred

def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    train_path = args.data_dir / "x_train_final.csv"
    test_path = args.data_dir / "x_test_final.csv"
    train_targets_path = args.targets_dir / "train_targets.csv"
    test_targets_path = args.targets_dir / "test_targets.csv"
    target_columns = TARGET_COLUMNS_BY_VERSION[args.target_version]
    
    # 1. Load text features FIRST and process them
    logger.info("Loading text data...")
    train_text_df = pd.read_csv(train_path, usecols=["clean_text"], nrows=args.max_rows)
    test_text_df = pd.read_csv(test_path, usecols=["clean_text"], nrows=args.max_rows)
    
    X_tfidf_train, X_tfidf_test = build_text_matrices(
        train_text_df["clean_text"].fillna(""), 
        test_text_df["clean_text"].fillna(""), 
        args
    )
    
    # Delete text raw data as soon as possible
    del train_text_df, test_text_df
    gc.collect()

    # 2. Load dense features (including FastText embeddings)
    logger.info("Loading dense features...")
    base_features = base_feature_columns(train_path)
    chunk_features = chunk_feature_columns(train_targets_path, target_columns)
    emo_features = emo_feature_columns(train_targets_path, target_columns) if args.target_version == "v3" else []
    
    X_dense_train, y_train, train_ids, train_meta = load_split(
        train_path, train_targets_path, base_features, chunk_features, 
        target_columns, emo_features, args.embeddings_dir, "train", args.max_rows, True
    )
    X_dense_test, y_test_proxy, test_ids, test_meta = load_split(
        test_path, test_targets_path, base_features, chunk_features, 
        target_columns, emo_features, args.embeddings_dir, "test", args.max_rows, False
    )
    
    # Ridge features: TF-IDF + FastText
    X_ridge_train, X_ridge_test = None, None
    if not args.skip_ridge:
        # X_dense_train contains embeddings at the end. Let's find where they start.
        emb_dim = 0
        if args.embeddings_dir:
            emb_path = args.embeddings_dir / "train_emb.npy"
            if emb_path.exists():
                emb_dim = np.load(emb_path).shape[1]
        
        logger.info(f"Preparing Ridge features (emb_dim={emb_dim})...")
        if emb_dim > 0:
            X_emb_train = X_dense_train[:, -emb_dim:]
            X_emb_test = X_dense_test[:, -emb_dim:]
            
            # Use a more memory-efficient hstack by avoiding intermediate sparse conversion if possible
            # but Ridge needs CSR.
            X_ridge_train = sparse.hstack([X_tfidf_train, sparse.csr_matrix(X_emb_train.astype(np.float32))]).tocsr()
            X_ridge_test = sparse.hstack([X_tfidf_test, sparse.csr_matrix(X_emb_test.astype(np.float32))]).tocsr()
            
            del X_emb_train, X_emb_test
        else:
            X_ridge_train = X_tfidf_train
            X_ridge_test = X_tfidf_test
        gc.collect()
    
    groups = (train_meta["source"].astype(str) + "_" + train_meta["date"].astype(str)).to_numpy()
    cv = GroupKFold(n_splits=args.cv_folds)
    
    final_test_preds = {}
    
    for axis_idx, target in enumerate(target_columns):
        logger.info(f"\n--- Training for {target} ---")
        y = y_train[:, axis_idx]
        
        oof_preds = []
        test_preds = []
        model_names = []
        
        # Ridge on Text + FastText
        if not args.skip_ridge:
            logger.info("Running Ridge on Text + FastText...")
            oof = np.zeros_like(y)
            t_preds = []
            for fold, (train_idx, val_idx) in enumerate(cv.split(X_ridge_train, y, groups)):
                mask = np.zeros(len(y), dtype=bool)
                mask[val_idx] = True
                o, t = fit_predict_ridge(X_ridge_train, y, X_ridge_test, mask, args)
                oof[val_idx] = o
                t_preds.append(t)
                logger.info(f"  Fold {fold+1} done")
            oof_preds.append(oof)
            test_preds.append(np.mean(t_preds, axis=0))
            model_names.append("Ridge")
            logger.info(f"Ridge CCC: {ccc(oof, y):.4f}")
            gc.collect()
            
        # LGBM Tabular
        if not args.skip_lgbm:
            logger.info("Running LGBM LinearTree...")
            oof = np.zeros_like(y)
            t_preds = []
            for fold, (train_idx, val_idx) in enumerate(cv.split(X_dense_train, y, groups)):
                mask = np.zeros(len(y), dtype=bool)
                mask[val_idx] = True
                o, t = fit_predict_lgbm(X_dense_train, y, X_dense_test, mask, args)
                oof[val_idx] = o
                t_preds.append(t)
                logger.info(f"  Fold {fold+1} done")
            oof_preds.append(oof)
            test_preds.append(np.mean(t_preds, axis=0))
            model_names.append("LGBM")
            logger.info(f"LGBM CCC: {ccc(oof, y):.4f}")
            gc.collect()

        # XGB Tabular
        if not args.skip_xgb:
            logger.info("Running XGBoost...")
            oof = np.zeros_like(y)
            t_preds = []
            for fold, (train_idx, val_idx) in enumerate(cv.split(X_dense_train, y, groups)):
                mask = np.zeros(len(y), dtype=bool)
                mask[val_idx] = True
                o, t = fit_predict_xgb(X_dense_train, y, X_dense_test, mask, args)
                oof[val_idx] = o
                t_preds.append(t)
                logger.info(f"  Fold {fold+1} done")
            oof_preds.append(oof)
            test_preds.append(np.mean(t_preds, axis=0))
            model_names.append("XGB")
            logger.info(f"XGB CCC: {ccc(oof, y):.4f}")
            gc.collect()

        # 3. Blending via NNLS
        logger.info("Blending models...")
        oof_matrix = np.column_stack(oof_preds)
        test_matrix = np.column_stack(test_preds)
        
        weights, _ = nnls(oof_matrix, y)
        weights /= (weights.sum() + 1e-12)
        logger.info(f"Weights: {dict(zip(model_names, weights.round(4)))}")
        
        blended_oof = oof_matrix @ weights
        blended_test = test_matrix @ weights
        logger.info(f"Blended OOF CCC: {ccc(blended_oof, y):.4f}")
        
        # 4. Per-source CCC Calibration
        logger.info("Applying per-source CCC calibration...")
        final_test_pred = np.zeros_like(blended_test)
        sources = train_meta["source"].to_numpy()
        test_sources = test_meta["source"].to_numpy()
        
        for source in np.unique(sources):
            train_mask = sources == source
            test_mask = test_sources == source
            if not test_mask.any(): continue
            
            s, i = fit_affine_calibration(blended_oof[train_mask], y[train_mask])
            final_test_pred[test_mask] = apply_affine(blended_test[test_mask], s, i)
            logger.info(f"  Source {source}: slope={s:.4f}, intercept={i:.4f}")
            
        # 5. Direct proxy blending
        if args.direct_weight > 0.0:
            direct_test = y_test_proxy[:, axis_idx]
            final_test_pred = (1.0 - args.direct_weight) * final_test_pred + args.direct_weight * direct_test
            logger.info(f"  Blended with direct proxy (weight={args.direct_weight})")
            
        final_test_preds[target] = final_test_pred

    # 5. Submission
    submission = pd.DataFrame({
        "id": test_ids,
        SUBMISSION_TARGETS[0]: final_test_preds[target_columns[0]],
        SUBMISSION_TARGETS[1]: final_test_preds[target_columns[1]]
    })
    validate_submission(submission, test_ids)
    submission.to_csv(args.output_dir / "submission.csv", index=False)
    logger.info(f"Wrote submission to {args.output_dir / 'submission.csv'}")

if __name__ == "__main__":
    main()
