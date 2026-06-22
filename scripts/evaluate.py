#!/usr/bin/env python3
"""
TakeMeter — Evaluation script.

Loads a fine-tuned DistilBERT classifier from ./model/ (or a path passed via
--model-path), reconstructs the EXACT same held-out TEST split that train.py
produced (stratified 70/15/15, random_state=42 — so there is NO leakage), runs
inference, and reports:

  - overall accuracy
  - per-class precision / recall / F1 (sklearn)
  - a rendered confusion matrix saved to outputs/confusion_matrix.png
  - outputs/evaluation_results.json containing the fine-tuned metrics plus a
    pre-allocated slot for the Groq zero-shot baseline metrics
  - the full list of wrong predictions (text, true, pred, confidence)

The label order is LOCKED and must match train.py so that label2id / id2label
line up with the fine-tuned model's classification head:

    argument -> 0, opinion -> 1, reaction -> 2

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --model-path ./model \\
        --data data/takemeter_dataset.csv --outputs outputs
"""

import argparse
import json
import os
import sys

# ---------------------------------------------------------------------------
# Locked label space — order is load-bearing (defines label2id / id2label).
# This MUST be identical to train.py or predictions will be silently mislabeled.
# ---------------------------------------------------------------------------
LABELS = ["argument", "opinion", "reaction"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

# Split config — kept in lockstep with train.py.
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
TRAIN_SIZE = 0.70
MAX_LENGTH = 256


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the fine-tuned TakeMeter classifier on the held-out test split."
    )
    parser.add_argument(
        "--model-path",
        default="./model",
        help="Path to the fine-tuned model directory (default: ./model).",
    )
    parser.add_argument(
        "--data",
        default="data/takemeter_dataset.csv",
        help="Path to the single labeled CSV the pipeline ingests "
        "(default: data/takemeter_dataset.csv).",
    )
    parser.add_argument(
        "--outputs",
        default="outputs",
        help="Directory for confusion_matrix.png and evaluation_results.json "
        "(default: outputs).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Inference batch size (default: 16).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=MAX_LENGTH,
        help=f"Tokenizer max sequence length (default: {MAX_LENGTH}).",
    )
    return parser.parse_args()


def load_test_split(data_path):
    """
    Recreate the exact stratified TEST split used by train.py.

    train.py performs a 70/15/15 stratified split with random_state=42 in TWO
    stages, and we must replay it IDENTICALLY here or the "test" rows will
    overlap the model's training data (leakage):

        1. Carve off 30% (val+test) — test_size=0.30, stratified, random_state=42.
        2. Split that 30% in half — test_size=0.50, stratified, random_state=42.
           The second half is the TEST set; the first half is val.

    Returning only that test slice guarantees the evaluator sees only rows the
    model never trained on. This mirrors train.py.stratified_split exactly.
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split

    if not os.path.exists(data_path):
        sys.exit(f"[evaluate] Dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    # Defensive: the locked schema is text,label,notes,source.
    for col in ("text", "label"):
        if col not in df.columns:
            sys.exit(f"[evaluate] Expected column '{col}' missing from {data_path}.")

    # Drop rows with empty text/label and normalize label strings.
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    unknown = sorted(set(df["label"]) - set(LABELS))
    if unknown:
        sys.exit(
            f"[evaluate] Dataset contains labels outside the locked taxonomy: "
            f"{unknown}. Expected only {LABELS}."
        )

    # Stage 1: carve off 30% (val+test), stratified — exactly as train.py.
    _train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df["label"].tolist(),
    )
    # Stage 2: split the held-out 30% in half -> val (15%) / test (15%).
    _val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df["label"].tolist(),
    )
    # _train_df / _val_df are the model's territory and must not leak into eval.
    del _train_df, _val_df

    test_df = test_df.reset_index(drop=True)
    return test_df


def load_model(model_path):
    """Load the fine-tuned model + tokenizer and the device to run on."""
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )
    except ImportError as exc:  # pragma: no cover - environment dependent
        sys.exit(
            "[evaluate] Missing dependencies (transformers/torch). "
            f"Install them in your environment first. Original error: {exc}"
        )

    if not os.path.isdir(model_path):
        sys.exit(
            f"[evaluate] Model directory not found: {model_path}. "
            "Train first or pass --model-path."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, tokenizer, device


def predict(model, tokenizer, device, texts, batch_size, max_length):
    """
    Run batched inference. Returns (pred_ids, confidences) where confidence is
    the softmax probability of the argmax class for each example.
    """
    import torch
    import torch.nn.functional as F

    pred_ids = []
    confidences = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = F.softmax(logits, dim=-1)
            conf, idx = torch.max(probs, dim=-1)
            pred_ids.extend(idx.cpu().tolist())
            confidences.extend(conf.cpu().tolist())

    return pred_ids, confidences


def map_model_label_order(model):
    """
    Resolve how the loaded model's head indices map to our LABELS.

    We labeled training data with LABEL2ID above. If the saved model carries its
    own id2label config, honor it (it should match); otherwise fall back to our
    locked order. This keeps the confusion matrix axes correct even if the model
    config stores a different ordering.
    """
    cfg = getattr(model, "config", None)
    cfg_id2label = getattr(cfg, "id2label", None) if cfg is not None else None

    if cfg_id2label:
        # transformers stores id2label keyed by int (or str-of-int).
        resolved = {}
        ok = True
        for k, v in cfg_id2label.items():
            try:
                resolved[int(k)] = str(v).strip().lower()
            except (TypeError, ValueError):
                ok = False
                break
        if ok and set(resolved.values()) == set(LABELS):
            return resolved

    return dict(ID2LABEL)


def compute_metrics(y_true_ids, y_pred_ids):
    """Accuracy + per-class precision/recall/F1 using the locked label order."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    label_ids = list(range(len(LABELS)))

    accuracy = float(accuracy_score(y_true_ids, y_pred_ids))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_ids,
        y_pred_ids,
        labels=label_ids,
        zero_division=0,
    )

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_ids,
        y_pred_ids,
        labels=label_ids,
        average="macro",
        zero_division=0,
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_ids,
        y_pred_ids,
        labels=label_ids,
        average="weighted",
        zero_division=0,
    )

    per_class = {}
    for i, label in enumerate(LABELS):
        per_class[label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    cm = confusion_matrix(y_true_ids, y_pred_ids, labels=label_ids)

    metrics = {
        "accuracy": accuracy,
        "per_class": per_class,
        "macro_avg": {
            "precision": float(macro_p),
            "recall": float(macro_r),
            "f1": float(macro_f1),
        },
        "weighted_avg": {
            "precision": float(weighted_p),
            "recall": float(weighted_r),
            "f1": float(weighted_f1),
        },
        "labels": list(LABELS),
        "confusion_matrix": cm.tolist(),
        "num_test_examples": int(len(y_true_ids)),
    }
    return metrics, cm


def save_confusion_matrix(cm, out_path):
    """Render and save the confusion matrix as a PNG (rows=true, cols=pred)."""
    import matplotlib

    matplotlib.use("Agg")  # headless / Colab-safe backend
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6, 5))
    cm = np.asarray(cm)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(LABELS)),
        yticks=np.arange(len(LABELS)),
        xticklabels=LABELS,
        yticklabels=LABELS,
        ylabel="True label",
        xlabel="Predicted label",
        title="TakeMeter — Fine-tuned Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate each cell with its count, with contrast-aware text color.
    thresh = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.outputs, exist_ok=True)

    # 1. Rebuild the exact held-out test split (no leakage).
    test_df = load_test_split(args.data)
    texts = test_df["text"].tolist()
    y_true_ids = [LABEL2ID[label] for label in test_df["label"].tolist()]

    print(f"[evaluate] Test examples: {len(texts)}")
    print(f"[evaluate] Loading model from: {args.model_path}")

    # 2. Load model + tokenizer.
    model, tokenizer, device = load_model(args.model_path)
    model_id2label = map_model_label_order(model)

    # 3. Inference.
    raw_pred_ids, confidences = predict(
        model, tokenizer, device, texts, args.batch_size, args.max_length
    )

    # Map model head indices -> our locked label ids (handles head/config order).
    pred_labels = [model_id2label.get(i, ID2LABEL.get(i, "argument")) for i in raw_pred_ids]
    y_pred_ids = [LABEL2ID[label] for label in pred_labels]

    # 4. Metrics + confusion matrix.
    metrics, cm = compute_metrics(y_true_ids, y_pred_ids)

    print(f"[evaluate] Accuracy: {metrics['accuracy']:.4f}")
    for label in LABELS:
        pc = metrics["per_class"][label]
        print(
            f"[evaluate]   {label:>9}: "
            f"P={pc['precision']:.3f} R={pc['recall']:.3f} "
            f"F1={pc['f1']:.3f} (n={pc['support']})"
        )

    # 5. Per-example dump (ALL test rows) + wrong-prediction subset.
    # per_example carries the softmax confidence + correctness for every test
    # row, which the calibration stretch (scripts/calibration.py) consumes and
    # which lets the README show a real mixed sample-classifications table.
    per_example = []
    wrong_predictions = []
    for idx in range(len(texts)):
        correct = y_true_ids[idx] == y_pred_ids[idx]
        row = {
            "text": texts[idx],
            "true": ID2LABEL[y_true_ids[idx]],
            "pred": ID2LABEL[y_pred_ids[idx]],
            "confidence": round(float(confidences[idx]), 4),
            "correct": bool(correct),
        }
        per_example.append(row)
        if not correct:
            wrong_predictions.append(row)
    print(
        f"[evaluate] Wrong predictions: {len(wrong_predictions)} / {len(texts)}"
    )

    # A small mixed sample for the README (a few correct, then any wrong),
    # ordered so the highest-confidence correct calls lead.
    correct_rows = sorted(
        (r for r in per_example if r["correct"]),
        key=lambda r: r["confidence"],
        reverse=True,
    )
    sample_classifications = correct_rows[:3] + wrong_predictions[:2]

    # 6. Save confusion matrix PNG.
    cm_path = os.path.join(args.outputs, "confusion_matrix.png")
    save_confusion_matrix(cm, cm_path)
    print(f"[evaluate] Saved confusion matrix -> {cm_path}")

    # 7. Write evaluation_results.json (with a baseline slot to fill in later).
    results = {
        "task": "TakeMeter — music discourse-quality classifier",
        "labels": list(LABELS),
        "label2id": LABEL2ID,
        "split": {
            "strategy": "stratified",
            "random_state": RANDOM_STATE,
            "train_size": TRAIN_SIZE,
            "val_size": VAL_SIZE,
            "test_size": TEST_SIZE,
            "num_test_examples": metrics["num_test_examples"],
        },
        "model_path": os.path.abspath(args.model_path),
        "fine_tuned": metrics,
        # Every test row with confidence + correctness (for calibration + samples).
        "per_example": per_example,
        "sample_classifications": sample_classifications,
        # Slot for the Groq llama-3.3-70b-versatile zero-shot baseline.
        # Populated by the baseline script / notebook section so this file holds
        # the full side-by-side comparison.
        "baseline": {
            "model": "llama-3.3-70b-versatile",
            "method": "zero-shot prompt (Groq)",
            "accuracy": None,
            "per_class": None,
            "macro_avg": None,
            "weighted_avg": None,
            "confusion_matrix": None,
            "note": "Fill in from the Groq zero-shot baseline run on the same test split.",
        },
        "wrong_predictions": wrong_predictions,
    }

    results_path = os.path.join(args.outputs, "evaluation_results.json")
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"[evaluate] Saved evaluation results -> {results_path}")


if __name__ == "__main__":
    main()
