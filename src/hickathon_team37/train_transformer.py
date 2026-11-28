from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from hickathon_team37.hybrid_targets import V3_TARGET_COLUMNS
from hickathon_team37.metrics import calibrate_to_reference, regression_metrics
from hickathon_team37.train_xgb import SUBMISSION_TARGETS, validate_submission

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a multilingual transformer on v3 proxy targets."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--targets-dir", type=Path, default=Path("outputs/targets_v3"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/full_run_v3"))
    parser.add_argument("--sample-submission", type=Path, default=Path("data/y_test_zero.csv"))
    parser.add_argument("--calibration-json", type=Path, default=None)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    return parser.parse_args()


class SpeechDataset(Dataset[tuple[str, np.ndarray]]):
    def __init__(self, texts: list[str], targets: np.ndarray) -> None:
        self.texts = texts
        self.targets = targets

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> tuple[str, np.ndarray]:
        return self.texts[index], self.targets[index]


class TransformerRegressor(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.1)
        self.output = nn.Linear(hidden_size, len(V3_TARGET_COLUMNS))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = encoded.last_hidden_state[:, 0]
        return torch.sigmoid(self.output(self.dropout(pooled)))


def load_split(
    data_dir: Path,
    targets_dir: Path,
    split: str,
    max_rows: int | None,
) -> tuple[pd.DataFrame, np.ndarray]:
    data_path = data_dir / f"x_{split}_final.csv"
    targets_path = targets_dir / f"{split}_targets.csv"
    data_columns = ["id", "source", "clean_text"]
    if split == "train":
        data_columns.append("date")
    frame = pd.read_csv(
        data_path,
        usecols=data_columns,
        dtype={"id": "int64", "source": "string"},
        nrows=max_rows,
    )
    targets = pd.read_csv(
        targets_path,
        usecols=["id", *V3_TARGET_COLUMNS],
        dtype={"id": "int64", **{column: "float32" for column in V3_TARGET_COLUMNS}},
        nrows=max_rows,
    )
    if not np.array_equal(frame["id"].to_numpy(), targets["id"].to_numpy()):
        raise ValueError(f"IDs or row order do not match between {data_path} and {targets_path}")
    labels = targets[list(V3_TARGET_COLUMNS)].to_numpy(dtype=np.float32)
    if not np.isfinite(labels).all():
        raise ValueError(f"Non-finite targets in {targets_path}")
    frame["clean_text"] = frame["clean_text"].fillna("").astype(str)
    return frame, labels


def load_reference(path: Path | None) -> dict[str, dict[str, float]] | None:
    if path is None:
        return None
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if "reference" not in payload:
        raise ValueError(f"Calibration file {path} is missing a 'reference' block")
    return payload["reference"]


def main() -> None:
    args = parse_args()
    if args.max_length < 2 or args.batch_size < 1 or args.epochs < 1:
        raise ValueError("--max-length, --batch-size, and --epochs must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} model={args.model_name}", flush=True)

    train_frame, labels = load_split(
        args.data_dir, args.targets_dir, "train", args.max_rows
    )
    test_frame, _ = load_split(args.data_dir, args.targets_dir, "test", args.max_rows)
    sample_path = args.sample_submission
    if not sample_path.exists():
        raise FileNotFoundError(f"Missing sample submission: {sample_path}")
    expected_ids = pd.read_csv(sample_path, usecols=["id"], nrows=args.max_rows)[
        "id"
    ].to_numpy(dtype=np.int64)
    test_ids = test_frame["id"].to_numpy(dtype=np.int64)
    if not np.array_equal(test_ids, expected_ids):
        raise ValueError(f"Test IDs/order do not match sample submission {sample_path}")

    groups = (
        train_frame["source"].astype(str)
        + "\x1f"
        + train_frame["date"].astype(str)
    ).to_numpy()
    if len(np.unique(groups)) < 2:
        raise ValueError("Grouped validation requires at least two source/date groups")
    train_index, valid_index = next(
        GroupShuffleSplit(
            n_splits=1, test_size=args.val_fraction, random_state=args.seed
        ).split(train_frame, labels, groups)
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    encoder = AutoModel.from_pretrained(args.model_name)
    model = TransformerRegressor(encoder, encoder.config.hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    def collate(
        batch: list[tuple[str, np.ndarray]],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        texts, values = zip(*batch)
        tokens = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        return tokens, torch.as_tensor(np.asarray(values), dtype=torch.float32)

    train_set = SpeechDataset(
        train_frame["clean_text"].tolist(), labels
    )
    train_loader = DataLoader(
        torch.utils.data.Subset(train_set, train_index),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        torch.utils.data.Subset(train_set, valid_index),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )
    loss_fn = nn.MSELoss()
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, object]] = []
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for step, (tokens, target) in enumerate(train_loader, start=1):
            tokens = {key: value.to(device) for key, value in tokens.items()}
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                prediction = model(**tokens)
                loss = loss_fn(prediction, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach()) * len(target)
            if step % 1000 == 0:
                print(
                    f"epoch={epoch + 1} step={step}/{len(train_loader)} "
                    f"batch_mse={float(loss.detach()):.5f}",
                    flush=True,
                )

        model.eval()
        valid_predictions: list[np.ndarray] = []
        with torch.no_grad():
            for tokens, _target in valid_loader:
                tokens = {key: value.to(device) for key, value in tokens.items()}
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=device.type == "cuda",
                ):
                    valid_predictions.append(model(**tokens).float().cpu().numpy())
        validation = np.concatenate(valid_predictions)
        validation_targets = labels[valid_index]
        validation_loss = float(np.mean((validation - validation_targets) ** 2))
        history.append(
            {
                "epoch": epoch + 1,
                "train_mse": train_loss / len(train_index),
                "validation_mse": validation_loss,
                "valence": regression_metrics(
                    validation[:, 0], validation_targets[:, 0]
                ),
                "arousal": regression_metrics(
                    validation[:, 1], validation_targets[:, 1]
                ),
            }
        )
        print(
            f"epoch={epoch + 1} train_mse={train_loss / len(train_index):.5f} "
            f"validation_mse={validation_loss:.5f}",
            flush=True,
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("Transformer training did not produce a best model")
    model.load_state_dict(best_state)
    model.eval()

    reference = load_reference(args.calibration_json)
    test_set = SpeechDataset(test_frame["clean_text"].tolist(), np.zeros((len(test_frame), 2)))
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for tokens, _target in test_loader:
            tokens = {key: value.to(device) for key, value in tokens.items()}
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                predictions.append(model(**tokens).float().cpu().numpy())
    prediction = np.concatenate(predictions).astype(np.float64)
    if reference is not None:
        for index, axis in enumerate(("valence", "arousal")):
            stats = reference[axis]
            prediction[:, index] = calibrate_to_reference(
                prediction[:, index], stats["mean"], stats["std"]
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = args.output_dir / "transformer"
    model.encoder.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    torch.save(model.output.state_dict(), model_dir / "regression_head.pt")
    predictions_frame = pd.DataFrame(
        {
            "id": test_ids,
            f"direct_{V3_TARGET_COLUMNS[0]}": np.nan,
            f"direct_{V3_TARGET_COLUMNS[1]}": np.nan,
            f"model_{V3_TARGET_COLUMNS[0]}": prediction[:, 0],
            f"model_{V3_TARGET_COLUMNS[1]}": prediction[:, 1],
        }
    )
    predictions_frame.to_csv(args.output_dir / "predictions.csv", index=False)
    submission = pd.DataFrame(
        {
            "id": test_ids,
            SUBMISSION_TARGETS[0]: prediction[:, 0],
            SUBMISSION_TARGETS[1]: prediction[:, 1],
        }
    )
    validate_submission(submission, test_ids)
    submission.to_csv(args.output_dir / "submission.csv", index=False)
    summary = {
        "model": args.model_name,
        "device": str(device),
        "epochs": len(history),
        "max_length": args.max_length,
        "train_rows": len(train_index),
        "validation_rows": len(valid_index),
        "test_rows": len(test_ids),
        "target_version": "v3",
        "validation_interpretation": "Metrics measure pseudo-target reproduction, not human sentiment accuracy.",
        "history": history,
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Wrote transformer predictions and submission to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
