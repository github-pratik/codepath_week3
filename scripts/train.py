#!/usr/bin/env python
"""TakeMeter — DistilBERT fine-tuning script.

Fine-tunes ``distilbert-base-uncased`` as a 3-way music-discourse-quality
classifier (argument / opinion / reaction) for the TakeMeter project
(r/LetsTalkMusic + r/indieheads).

Pipeline:
    1. Load ``data/takemeter_dataset.csv`` (columns: text,label,notes,source).
    2. Stratified 70/15/15 train/val/test split (random_state=42).
    3. Tokenize with the distilbert-base-uncased tokenizer.
    4. Fine-tune DistilBertForSequenceClassification (num_labels=3) via the
       Hugging Face ``Trainer`` with documented defaults
       (3 epochs, lr 2e-5, train batch size 16).
    5. Save the model + tokenizer to ``./model/``.

Designed to run on Google Colab / a T4 GPU, or on any machine with PyTorch
(it falls back to CPU automatically — the Trainer picks the device).

Usage:
    python scripts/train.py
    python scripts/train.py --epochs 4 --lr 3e-5 --batch_size 32 \\
        --data data/takemeter_dataset.csv --out ./model/

Dependencies:
    pip install torch transformers datasets scikit-learn pandas numpy
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

import torch
from datasets import Dataset
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    Trainer,
    TrainingArguments,
)

# --- Label maps -------------------------------------------------------------
# Order matters: this fixes the label2id / id2label mapping used at train and
# inference time. Do not reorder.
LABELS = ["argument", "opinion", "reaction"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments with documented training defaults."""
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT for TakeMeter (3-way classifier).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--epochs", type=int, default=3, help="Number of training epochs."
    )
    parser.add_argument(
        "--lr", type=float, default=2e-5, help="Learning rate (AdamW)."
    )
    parser.add_argument(
        "--batch_size", type=int, default=16, help="Per-device train batch size."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/takemeter_dataset.csv",
        help="Path to the dataset CSV (columns: text,label,notes,source).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="./model/",
        help="Output directory for the saved model + tokenizer.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for the split."
    )
    return parser.parse_args()


def load_dataframe(data_path: str) -> pd.DataFrame:
    """Load and validate the dataset CSV."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(
            "Dataset must contain 'text' and 'label' columns; "
            f"got columns: {list(df.columns)}"
        )

    # Drop rows with missing text/label and normalize labels.
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    unknown = sorted(set(df["label"]) - set(LABELS))
    if unknown:
        raise ValueError(
            f"Found unknown label(s) {unknown}. Expected one of: {LABELS}"
        )

    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df


def stratified_split(
    df: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/15/15 train/val/test split."""
    labels = df["label"].tolist()

    # First carve off 30% (val + test), stratified.
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=labels,
    )

    # Split the held-out 30% in half -> 15% / 15%.
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["label"].tolist(),
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def to_hf_dataset(df: pd.DataFrame, tokenizer: DistilBertTokenizerFast) -> Dataset:
    """Convert a DataFrame into a tokenized Hugging Face Dataset."""
    frame = pd.DataFrame(
        {
            "text": df["text"].tolist(),
            "labels": [LABEL2ID[label] for label in df["label"].tolist()],
        }
    )
    dataset = Dataset.from_pandas(frame, preserve_index=False)

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    dataset = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    dataset.set_format(
        type="torch", columns=["input_ids", "attention_mask", "labels"]
    )
    return dataset


def compute_metrics(eval_pred):
    """Compute accuracy and macro/weighted F1 for evaluation."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    precision, recall, _, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": precision,
        "macro_recall": recall,
    }


def main() -> None:
    """Entry point: load, split, tokenize, train, evaluate, and save."""
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] Using device: {device}")
    print(f"[train] Labels (id order): {LABELS}")

    # --- Data ---------------------------------------------------------------
    df = load_dataframe(args.data)
    print(f"[train] Loaded {len(df)} rows from {args.data}")
    print(f"[train] Label distribution:\n{df['label'].value_counts()}")

    train_df, val_df, test_df = stratified_split(df, args.seed)
    print(
        f"[train] Split sizes -> train={len(train_df)} "
        f"val={len(val_df)} test={len(test_df)}"
    )

    # --- Tokenizer + datasets ----------------------------------------------
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    train_ds = to_hf_dataset(train_df, tokenizer)
    val_ds = to_hf_dataset(val_df, tokenizer)
    test_ds = to_hf_dataset(test_df, tokenizer)

    # --- Model --------------------------------------------------------------
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # --- Training arguments (documented defaults) --------------------------
    training_args = TrainingArguments(
        output_dir=os.path.join(args.out, "checkpoints"),
        num_train_epochs=args.epochs,          # default 3
        learning_rate=args.lr,                  # default 2e-5
        per_device_train_batch_size=args.batch_size,   # default 16
        per_device_eval_batch_size=max(args.batch_size, 32),
        weight_decay=0.01,
        warmup_steps=10,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,  # transformers >=5 renamed `tokenizer`
        compute_metrics=compute_metrics,
    )

    # --- Train --------------------------------------------------------------
    print("[train] Starting fine-tuning ...")
    trainer.train()

    # --- Evaluate on held-out test set -------------------------------------
    print("[train] Evaluating on the test split ...")
    test_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")
    print(f"[train] Test metrics: {test_metrics}")

    # --- Save model + tokenizer --------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"[train] Saved model + tokenizer to: {args.out}")


if __name__ == "__main__":
    main()
