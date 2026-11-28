from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hickathon_team37.lexicon_targets import SOURCE_LANGUAGE, TARGET_COLUMNS
from hickathon_team37.train_xgb import (
    DIRECT_LABEL_FEATURES,
    META_COLUMNS,
    make_matrix,
    regression_metrics,
)

GROUP_NAMES = (
    "full_reference",
    "drop_exact_copy",
    "drop_mean_copies",
    "base_plus_structure",
    "base_only",
    "non_lexicon",
    "non_lexicon_plus_structure",
)
MEAN_WEIGHTS = ("uniform", "len", "hit", "int", "sal", "rel")
STRUCTURAL_SUFFIXES = ("n_chunks", "total_words", "total_hits", "coverage")
LO_SOURCE_GROUPS = ("full_reference", "drop_exact_copy", "base_only", "non_lexicon")
IMPORTANCE_GROUPS = ("full_reference", "drop_exact_copy")
GROUP_DESCRIPTIONS = {
    "full_reference": "Current production features; reproduces the ~0.999 baseline.",
    "drop_exact_copy": "Production features minus win100_hit_V/A, which equal the target.",
    "drop_mean_copies": "Drop all uniform/len/hit/int/sal/rel chunk means; keep std/q90 and structural counts.",
    "base_plus_structure": "x_train features plus chunk counts/coverage only.",
    "base_only": "x_train numeric features plus source indicators; no target-file features.",
    "non_lexicon": "base_only minus nrc_* features; glove/ctx/native/en and source only.",
    "non_lexicon_plus_structure": "non_lexicon plus chunk counts/coverage.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leakage audit and feature ablations for the lexicon proxy targets."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--targets-dir", type=Path, default=Path("outputs/targets"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ablation"))
    parser.add_argument("--groups", nargs="+", default=list(GROUP_NAMES), choices=GROUP_NAMES)
    parser.add_argument("--targets", nargs="+", default=list(TARGET_COLUMNS), choices=TARGET_COLUMNS)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-rounds", type=int, default=1000)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nthread", type=int, default=16)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-bin", type=int, default=256)
    parser.add_argument(
        "--leave-one-source-out",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--linear-baseline",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--linear-max-rows", type=int, default=200000)
    parser.add_argument("--linear-alpha", type=float, default=1.0)
    parser.add_argument(
        "--save-predictions",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--diagnostics-rows", type=int, default=100000)
    parser.add_argument("--verbose-eval", type=int, default=0)
    args = parser.parse_args()
    if args.max_rows is not None and args.max_rows < 100:
        raise ValueError("--max-rows must be at least 100 when provided")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1")
    return args


def is_chunk_column(column: str) -> bool:
    return column.startswith(("sent_", "win100_"))


def is_value_column(column: str) -> bool:
    return is_chunk_column(column) and column.endswith(("_V", "_A"))


def is_structural_column(column: str) -> bool:
    return is_chunk_column(column) and not is_value_column(column)


def is_mean_weight_column(column: str) -> bool:
    if not is_value_column(column):
        return False
    return any(
        column.startswith(f"sent_{weight}_") or column.startswith(f"win100_{weight}_")
        for weight in MEAN_WEIGHTS
    )


def select_features(
    base_all: list[str], chunk_all: list[str], group: str
) -> tuple[list[str], list[str]]:
    if group not in GROUP_NAMES:
        raise ValueError(f"Unknown ablation group: {group}")
    base = list(base_all)
    chunk = [column for column in chunk_all if column not in DIRECT_LABEL_FEATURES]

    if group == "drop_exact_copy":
        chunk = [column for column in chunk if column not in ("win100_hit_V", "win100_hit_A")]
    elif group == "drop_mean_copies":
        chunk = [column for column in chunk if not is_mean_weight_column(column)]
    elif group == "base_plus_structure":
        chunk = [column for column in chunk if is_structural_column(column)]
    elif group == "base_only":
        chunk = []
    elif group == "non_lexicon":
        base = [column for column in base if not column.startswith("nrc_")]
        chunk = []
    elif group == "non_lexicon_plus_structure":
        base = [column for column in base if not column.startswith("nrc_")]
        chunk = [column for column in chunk if is_structural_column(column)]

    leaked = DIRECT_LABEL_FEATURES & (set(base) | set(chunk))
    if leaked:
        raise ValueError(f"Group {group} exposes direct label features: {sorted(leaked)}")
    return base, chunk


@dataclass
class RawData:
    ids: np.ndarray
    base_all: list[str]
    chunk_all: list[str]
    base_values: np.ndarray
    chunk_values: np.ndarray
    source_names: list[str]
    source_features: np.ndarray
    sources: np.ndarray
    dates: np.ndarray
    labels: np.ndarray
    coverage: np.ndarray | None
    has_lexicon_hits: np.ndarray | None


def load_raw(data_path: Path, target_path: Path, max_rows: int | None) -> RawData:
    data_header = pd.read_csv(data_path, nrows=0).columns.tolist()
    target_header = pd.read_csv(target_path, nrows=0).columns.tolist()

    missing_targets = set(TARGET_COLUMNS) - set(target_header)
    if missing_targets:
        raise ValueError(f"Missing pseudo-target columns in {target_path}: {sorted(missing_targets)}")

    base_all = [column for column in data_header if column not in META_COLUMNS]
    chunk_all = [
        column
        for column in target_header
        if is_chunk_column(column) and column not in DIRECT_LABEL_FEATURES
    ]
    if not base_all:
        raise ValueError(f"No base numeric features found in {data_path}")
    if not chunk_all:
        raise ValueError(f"No chunk features found in {target_path}")

    data_columns = ["id", "source", "date", *base_all]
    data_dtype: dict[str, str] = {column: "float32" for column in base_all}
    data_dtype.update({"id": "int64", "source": "string", "date": "string"})
    frame = pd.read_csv(
        data_path,
        usecols=data_columns,
        dtype=data_dtype,
        nrows=max_rows,
    )

    meta_columns = [
        column for column in ("sent_coverage", "has_lexicon_hits") if column in target_header
    ]
    target_columns = list(
        dict.fromkeys(["id", *TARGET_COLUMNS, *chunk_all, *meta_columns])
    )
    target_dtype: dict[str, str] = {
        column: "float32" for column in (*TARGET_COLUMNS, *chunk_all, *meta_columns)
    }
    target_dtype["id"] = "int64"
    targets = pd.read_csv(
        target_path,
        usecols=target_columns,
        dtype=target_dtype,
        nrows=max_rows,
    )

    if len(frame) != len(targets) or not np.array_equal(
        frame["id"].to_numpy(), targets["id"].to_numpy()
    ):
        raise ValueError(f"IDs or row order do not match between {data_path} and {target_path}")
    if not np.isfinite(targets[list(TARGET_COLUMNS)].to_numpy()).all():
        raise ValueError(f"Non-finite pseudo-targets found in {target_path}")
    if frame["source"].isna().any():
        raise ValueError(f"Missing source values in {data_path}")
    unknown_sources = sorted(set(frame["source"].dropna()) - set(SOURCE_LANGUAGE))
    if unknown_sources:
        raise ValueError(f"Unsupported sources in {data_path}: {unknown_sources}")

    source_names = sorted(SOURCE_LANGUAGE)
    source_features = np.column_stack(
        [
            frame["source"].eq(source).to_numpy(dtype=np.float32)
            for source in source_names
        ]
    )

    base_values = frame[base_all].to_numpy(dtype=np.float32, copy=True)
    chunk_values = targets[chunk_all].to_numpy(dtype=np.float32, copy=True)
    labels = targets[list(TARGET_COLUMNS)].to_numpy(dtype=np.float32, copy=True)
    coverage = (
        targets["sent_coverage"].to_numpy(dtype=np.float32, copy=True)
        if "sent_coverage" in targets
        else None
    )
    has_lexicon_hits = (
        targets["has_lexicon_hits"].to_numpy(dtype=np.float32, copy=True)
        if "has_lexicon_hits" in targets
        else None
    )
    ids = frame["id"].to_numpy(dtype=np.int64, copy=True)
    sources = frame["source"].astype(str).to_numpy()
    dates = frame["date"].astype(str).to_numpy()

    del frame, targets
    gc.collect()

    return RawData(
        ids=ids,
        base_all=base_all,
        chunk_all=chunk_all,
        base_values=base_values,
        chunk_values=chunk_values,
        source_names=source_names,
        source_features=source_features,
        sources=sources,
        dates=dates,
        labels=labels,
        coverage=coverage,
        has_lexicon_hits=has_lexicon_hits,
    )


def build_group(raw: RawData, group: str) -> tuple[np.ndarray, list[str]]:
    base_columns, chunk_columns = select_features(raw.base_all, raw.chunk_all, group)
    base_index = [raw.base_all.index(column) for column in base_columns]
    chunk_index = [raw.chunk_all.index(column) for column in chunk_columns]

    parts = []
    if base_index:
        parts.append(raw.base_values[:, base_index])
    if chunk_index:
        parts.append(raw.chunk_values[:, chunk_index])
    parts.append(raw.source_features)
    features = np.column_stack(parts) if len(parts) > 1 else parts[0]
    feature_names = base_columns + chunk_columns + raw.source_names
    return features, feature_names


def production_split(
    group_keys: np.ndarray, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import GroupShuffleSplit

    if len(np.unique(group_keys)) < 2:
        raise ValueError(
            "Grouped validation requires at least two source/date groups; "
            "increase --max-rows or run on the full training file"
        )
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_index, valid_index = next(
        splitter.split(np.zeros(len(group_keys)), groups=group_keys)
    )
    return train_index, valid_index


def leave_one_source_splits(
    sources: np.ndarray,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    splits = []
    for source in sorted(np.unique(sources)):
        valid = sources == source
        train = ~valid
        if train.sum() == 0 or valid.sum() == 0:
            continue
        splits.append((f"lo_source:{source}", train, valid))
    return splits


def xgb_params(args: argparse.Namespace) -> dict[str, object]:
    return {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "max_depth": args.max_depth,
        "eta": args.learning_rate,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "lambda": 1.0,
        "max_bin": args.max_bin,
        "nthread": args.nthread,
        "seed": args.seed,
        "eval_metric": "rmse",
        "verbosity": 0,
    }


def fit_predict_xgb(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    params: dict[str, object],
    args: argparse.Namespace,
) -> tuple[np.ndarray, int, dict[str, dict[str, float]]]:
    dtrain = make_matrix(x_train, args.nthread, args.max_bin, label=y_train)
    dvalid = make_matrix(
        x_valid, args.nthread, args.max_bin, label=y_valid, ref=dtrain
    )
    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=args.max_rounds,
        evals=[(dvalid, "valid")],
        early_stopping_rounds=args.early_stopping_rounds,
        verbose_eval=args.verbose_eval,
    )
    best_iteration = booster.best_iteration
    rounds = args.max_rounds if best_iteration is None else best_iteration + 1
    prediction = np.clip(
        booster.predict(dvalid, iteration_range=(0, rounds)), 0.0, 1.0
    )

    importance: dict[str, dict[str, float]] = {}
    for kind in ("gain", "weight", "cover"):
        for key, value in booster.get_score(importance_type=kind).items():
            importance.setdefault(key, {})[kind] = float(value)

    del dtrain, dvalid, booster
    gc.collect()
    return prediction, int(rounds), importance


def fit_predict_linear(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    rng = np.random.default_rng(args.seed)
    if len(x_train) > args.linear_max_rows:
        index = rng.choice(len(x_train), size=args.linear_max_rows, replace=False)
        x_train = x_train[index]
        y_train = y_train[index]
    scaler = StandardScaler()
    transformed = scaler.fit_transform(x_train)
    model = Ridge(alpha=args.linear_alpha, solver="lsqr")
    model.fit(transformed, y_train)
    prediction = model.predict(scaler.transform(x_valid))
    return np.clip(prediction, 0.0, 1.0)


def evaluate(prediction: np.ndarray, actual: np.ndarray) -> dict[str, float | int | None]:
    metrics = regression_metrics(prediction, actual)
    return {
        "n": int(len(actual)),
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
    }


def mean_baseline(y_train: np.ndarray, y_valid: np.ndarray) -> dict[str, float | int | None]:
    prediction = np.full_like(y_valid, float(np.mean(y_train)))
    return evaluate(prediction, y_valid)


def compute_diagnostics(
    raw: RawData, diagnostics_rows: int, seed: int
) -> tuple[dict[str, object], dict[str, dict[str, dict[str, float]]], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    sample_size = min(len(raw.ids), diagnostics_rows)
    sample_index = np.sort(rng.choice(len(raw.ids), size=sample_size, replace=False))

    identity: dict[str, object] = {}
    for axis in ("V", "A"):
        sent_column = f"sent_hit_{axis}"
        win_column = f"win100_hit_{axis}"
        if sent_column not in raw.chunk_all or win_column not in raw.chunk_all:
            continue
        sent_values = raw.chunk_values[
            sample_index, raw.chunk_all.index(sent_column)
        ].astype(np.float64)
        win_values = raw.chunk_values[
            sample_index, raw.chunk_all.index(win_column)
        ].astype(np.float64)
        difference = np.abs(sent_values - win_values)
        identity[axis] = {
            "sent_column": sent_column,
            "win_column": win_column,
            "n": int(len(difference)),
            "max_abs_diff": float(np.max(difference)),
            "exact_fraction": float(np.mean(difference == 0.0)),
        }

    feature_names = raw.base_all + raw.chunk_all
    feature_values = np.column_stack(
        [raw.base_values[sample_index], raw.chunk_values[sample_index]]
    )
    axis_suffix = {"proxy_valence": "V", "proxy_arousal": "A"}
    diagnostics_rows_out: list[dict[str, object]] = []
    single_feature_baselines: dict[str, dict[str, dict[str, float]]] = {}

    for target_index, target in enumerate(TARGET_COLUMNS):
        y = raw.labels[sample_index, target_index].astype(np.float64)
        y_mean = float(np.mean(y))
        total_sum_squares = float(np.sum((y - y_mean) ** 2))
        correlations = np.full(len(feature_names), np.nan)
        r2_values = np.full(len(feature_names), np.nan)

        for column_index, feature_name in enumerate(feature_names):
            values = feature_values[:, column_index].astype(np.float64)
            if values.std() == 0.0:
                continue
            correlation = float(np.corrcoef(values, y)[0, 1])
            clipped = np.clip(values, 0.0, 1.0)
            residual_sum_squares = float(np.sum((clipped - y) ** 2))
            r2 = (
                1.0 - residual_sum_squares / total_sum_squares
                if total_sum_squares > 0.0
                else float("nan")
            )
            correlations[column_index] = correlation
            r2_values[column_index] = r2
            diagnostics_rows_out.append(
                {
                    "target": target,
                    "feature": feature_name,
                    "family": "chunk" if feature_name in raw.chunk_all else "base",
                    "corr_with_target": correlation,
                    "single_feature_r2": r2,
                }
            )

        suffix = axis_suffix[target]
        for feature_name in (
            f"win100_hit_{suffix}",
            f"nrc_{suffix}_mean",
            f"sent_hit_{suffix}",
        ):
            if feature_name not in feature_names:
                continue
            column_index = feature_names.index(feature_name)
            single_feature_baselines.setdefault(target, {})[feature_name] = {
                "corr_with_target": float(np.nan_to_num(correlations[column_index])),
                "single_feature_r2": float(np.nan_to_num(r2_values[column_index])),
            }

    diagnostics = pd.DataFrame(diagnostics_rows_out)
    diagnostics["abs_corr"] = diagnostics["corr_with_target"].abs()
    diagnostics = diagnostics.sort_values(
        ["target", "abs_corr"], ascending=[True, False]
    )

    duplicate_pairs: list[dict[str, object]] = []
    for target in TARGET_COLUMNS:
        subset = diagnostics[diagnostics["target"] == target].head(30)
        top_features = subset["feature"].tolist()
        if len(top_features) < 2:
            continue
        indices = [feature_names.index(name) for name in top_features]
        matrix = feature_values[:, indices].astype(np.float64)
        corr_matrix = np.corrcoef(matrix, rowvar=False)
        for i in range(len(top_features)):
            for j in range(i + 1, len(top_features)):
                if not np.isfinite(corr_matrix[i, j]):
                    continue
                if abs(corr_matrix[i, j]) >= 0.99:
                    duplicate_pairs.append(
                        {
                            "target": target,
                            "feature_a": top_features[i],
                            "feature_b": top_features[j],
                            "corr": float(corr_matrix[i, j]),
                        }
                    )

    leakage = {
        "hit_aggregate_identity": identity,
        "top_duplicate_pairs": duplicate_pairs,
        "single_feature_baselines": single_feature_baselines,
    }
    return leakage, single_feature_baselines, diagnostics


def _safe_name(value: str) -> str:
    return value.replace(":", "-").replace("/", "-").replace(" ", "_")


def run_study(args: argparse.Namespace) -> dict[str, object]:
    train_path = args.data_dir / "x_train_final.csv"
    target_path = args.targets_dir / "train_targets.csv"
    for path in (train_path, target_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = output_dir / "predictions"
    if args.save_predictions:
        predictions_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {train_path} and {target_path}")
    raw = load_raw(train_path, target_path, args.max_rows)
    group_keys = np.array(
        [f"{source}\x1f{date}" for source, date in zip(raw.sources, raw.dates)]
    )
    train_index, valid_index = production_split(
        group_keys, args.val_fraction, args.seed
    )
    print(
        f"Rows: {len(raw.ids)}; production split: {len(train_index)} train / "
        f"{len(valid_index)} valid; groups: {len(np.unique(group_keys))}"
    )

    params = xgb_params(args)
    results: list[dict[str, object]] = []
    importance_rows: list[dict[str, object]] = []
    group_feature_counts: dict[str, dict[str, int]] = {}

    for group in args.groups:
        features, feature_names = build_group(raw, group)
        base_columns, chunk_columns = select_features(
            raw.base_all, raw.chunk_all, group
        )
        group_feature_counts[group] = {
            "base_features": len(base_columns),
            "chunk_features": len(chunk_columns),
            "total_features": len(feature_names),
        }
        print(
            f"[{group}] features={len(feature_names)} "
            f"(base={len(base_columns)}, chunk={len(chunk_columns)})"
        )

        split_specs: list[tuple[str, np.ndarray, np.ndarray]] = [
            ("grouped", train_index, valid_index)
        ]
        if args.leave_one_source_out and group in LO_SOURCE_GROUPS:
            split_specs.extend(leave_one_source_splits(raw.sources))

        for split_name, split_train, split_valid in split_specs:
            x_train = features[split_train]
            x_valid = features[split_valid]
            print(
                f"  [{split_name}] train={len(split_train)} valid={len(split_valid)}"
            )
            for target_index, target in enumerate(args.targets):
                target_index_all = TARGET_COLUMNS.index(target)
                y_train = raw.labels[split_train, target_index_all]
                y_valid = raw.labels[split_valid, target_index_all]

                prediction, rounds, importance = fit_predict_xgb(
                    x_train, y_train, x_valid, y_valid, params, args
                )
                metrics = evaluate(prediction, y_valid)
                results.append(
                    {
                        "group": group,
                        "target": target,
                        "split": split_name,
                        "model": "xgboost",
                        "best_iteration": rounds,
                        **metrics,
                    }
                )
                print(
                    f"    {target} xgboost R2={metrics['r2']:.5f} "
                    f"RMSE={metrics['rmse']:.6f} rounds={rounds}"
                )

                if args.linear_baseline:
                    linear_prediction = fit_predict_linear(
                        x_train, y_train, x_valid, args
                    )
                    linear_metrics = evaluate(linear_prediction, y_valid)
                    results.append(
                        {
                            "group": group,
                            "target": target,
                            "split": split_name,
                            "model": "ridge",
                            "best_iteration": None,
                            **linear_metrics,
                        }
                    )
                    print(
                        f"    {target} ridge   R2={linear_metrics['r2']:.5f} "
                        f"RMSE={linear_metrics['rmse']:.6f}"
                    )

                baseline_metrics = mean_baseline(y_train, y_valid)
                results.append(
                    {
                        "group": group,
                        "target": target,
                        "split": split_name,
                        "model": "mean",
                        "best_iteration": None,
                        **baseline_metrics,
                    }
                )

                if args.save_predictions:
                    prediction_frame = pd.DataFrame(
                        {
                            "id": raw.ids[split_valid],
                            "actual": y_valid,
                            "prediction": prediction,
                        }
                    )
                    file_name = (
                        f"{_safe_name(group)}__{_safe_name(target)}__"
                        f"{_safe_name(split_name)}.csv.gz"
                    )
                    prediction_frame.to_csv(
                        predictions_dir / file_name, index=False, compression="gzip"
                    )

                if group in IMPORTANCE_GROUPS and split_name == "grouped":
                    for key, values in importance.items():
                        try:
                            feature_index = int(key[1:])
                            feature_name = feature_names[feature_index]
                        except (ValueError, IndexError):
                            continue
                        importance_rows.append(
                            {
                                "group": group,
                                "target": target,
                                "feature": feature_name,
                                "gain": values.get("gain", 0.0),
                                "weight": values.get("weight", 0.0),
                                "cover": values.get("cover", 0.0),
                            }
                        )

            del x_train, x_valid
            gc.collect()

        del features
        gc.collect()

    summary = pd.DataFrame(results)
    reference = summary[summary["group"] == "full_reference"][
        ["target", "split", "model", "r2"]
    ].rename(columns={"r2": "reference_r2"})
    if len(reference) > 0:
        summary = summary.merge(
            reference, on=["target", "split", "model"], how="left"
        )
        summary["delta_r2_vs_full_reference"] = (
            summary["r2"] - summary["reference_r2"]
        )
    else:
        summary["reference_r2"] = np.nan
        summary["delta_r2_vs_full_reference"] = np.nan

    print("Computing leakage diagnostics")
    leakage, _, diagnostics = compute_diagnostics(
        raw, args.diagnostics_rows, args.seed
    )

    summary_columns = [
        "group",
        "target",
        "split",
        "model",
        "n",
        "rmse",
        "mae",
        "r2",
        "reference_r2",
        "delta_r2_vs_full_reference",
        "best_iteration",
    ]
    summary = summary[summary_columns]
    summary.to_csv(output_dir / "summary.csv", index=False)
    diagnostics.to_csv(output_dir / "diagnostics.csv", index=False)

    importance_frame = pd.DataFrame(importance_rows)
    if len(importance_frame) > 0:
        importance_frame = importance_frame.sort_values(
            ["group", "target", "gain"], ascending=[True, True, False]
        )
    importance_frame.to_csv(output_dir / "feature_importance.csv", index=False)

    parameters = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
    }
    metrics = {
        "description": (
            "Leakage audit and feature ablations. Metrics measure reproduction "
            "of the lexicon pseudo-targets, not human sentiment accuracy."
        ),
        "parameters": parameters,
        "groups": group_feature_counts,
        "group_descriptions": GROUP_DESCRIPTIONS,
        "runs": summary.to_dict(orient="records"),
        "leakage": leakage,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, default=float)

    del raw
    gc.collect()
    print(f"Wrote ablation outputs to {output_dir}")
    return metrics


def main() -> None:
    run_study(parse_args())


if __name__ == "__main__":
    main()
