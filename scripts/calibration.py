#!/usr/bin/env python
"""TakeMeter — confidence calibration (STRETCH).

Answers a single question for the fine-tuned 3-way music-discourse classifier
(argument / opinion / reaction): **are the model's confidence scores
meaningful?** Concretely — does a 90%-confident prediction land correct more
often than a 60%-confident one?

It does this with a classic *reliability analysis*:

    1. Collect, for every example in the held-out test split, the model's
       predicted confidence (the softmax probability of the predicted class)
       and whether that prediction was correct (1/0).
    2. Bin the predictions by confidence into deciles (10 equal-width bins over
       [0, 1]).
    3. For each bin, compute the empirical accuracy and the mean confidence.
    4. Print a reliability table (per-bin count, mean confidence, accuracy, gap)
       plus headline calibration metrics (ECE / MCE / Brier) and the direct
       answer to the 90%-vs-60% question.
    5. Save ``outputs/calibration.png`` — a reliability diagram (accuracy vs.
       confidence, with the y=x perfect-calibration line).

Two ways to get the per-example confidences + correctness:

  * **Read** them from ``outputs/evaluation_results.json`` (default). The script
    is tolerant of several plausible JSON shapes (see ``load_from_json``).
  * **Recompute** them by re-running the fine-tuned model over the exact test
    split. Triggered with ``--recompute`` (or automatically if the JSON has no
    usable per-example confidence data). This reproduces the train.py split
    exactly: stratified 70/15/15, ``random_state=42``.

Usage:
    python scripts/calibration.py
    python scripts/calibration.py --input outputs/evaluation_results.json
    python scripts/calibration.py --recompute --model ./model/ \\
        --data data/takemeter_dataset.csv
    python scripts/calibration.py --bins 10 --out outputs/calibration.png

Dependencies:
    Always: numpy, matplotlib.
    Only for --recompute: torch, transformers, scikit-learn, pandas.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless / no display required
import matplotlib.pyplot as plt  # noqa: E402

# --- Label maps -------------------------------------------------------------
# Must match scripts/train.py exactly. Order fixes label2id; do not reorder.
LABELS = ["argument", "opinion", "reaction"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
DEFAULT_SEED = 42


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Confidence calibration / reliability analysis for the TakeMeter "
            "fine-tuned classifier."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        default="outputs/evaluation_results.json",
        help="Path to evaluation_results.json with per-example confidences.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help=(
            "Ignore the JSON and recompute per-example confidences by running "
            "the fine-tuned model over the test split (needs --model)."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="./model/",
        help="Path to the fine-tuned model dir (used only when recomputing).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/takemeter_dataset.csv",
        help="Dataset CSV (used only when recomputing the test split).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for the split (must match train.py to reproduce it).",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=10,
        help="Number of confidence bins (10 = deciles).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/calibration.png",
        help="Output path for the reliability diagram PNG.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Loading per-example (confidence, correct) pairs
# ---------------------------------------------------------------------------
def _coerce_correct(record: dict) -> Optional[int]:
    """Best-effort extraction of a 0/1 correctness flag from one record."""
    for key in ("correct", "is_correct", "correctness", "hit"):
        if key in record and record[key] is not None:
            return int(bool(record[key]))

    # Otherwise compare predicted vs. true label under several common key names.
    pred = None
    for key in ("predicted_label", "pred_label", "prediction", "pred", "predicted"):
        if key in record and record[key] is not None:
            pred = record[key]
            break
    true = None
    for key in ("true_label", "label", "gold", "actual", "target", "y_true"):
        if key in record and record[key] is not None:
            true = record[key]
            break
    if pred is None or true is None:
        return None

    return int(_normalize_label(pred) == _normalize_label(true))


def _normalize_label(value) -> str:
    """Normalize a label that may be an int id or a (possibly cased) string."""
    if isinstance(value, bool):  # guard: bool is a subclass of int
        return str(value)
    if isinstance(value, (int, np.integer)):
        return ID2LABEL.get(int(value), str(value))
    text = str(value).strip().lower()
    # Numeric strings -> id mapping.
    if text.isdigit():
        return ID2LABEL.get(int(text), text)
    return text


def _coerce_confidence(record: dict) -> Optional[float]:
    """Best-effort extraction of the predicted-class confidence from a record."""
    # Direct scalar confidence under a variety of key names.
    for key in ("confidence", "conf", "score", "max_prob", "prob", "probability"):
        if key in record and record[key] is not None:
            try:
                val = float(record[key])
            except (TypeError, ValueError):
                continue
            return val

    # Full probability vectors -> take the max (the predicted-class prob).
    for key in ("probs", "probabilities", "softmax", "scores", "logits"):
        if key in record and record[key] is not None:
            vec = record[key]
            if isinstance(vec, dict):
                vec = list(vec.values())
            try:
                arr = np.asarray(vec, dtype=float).ravel()
            except (TypeError, ValueError):
                continue
            if arr.size == 0:
                continue
            if key == "logits":  # logits need a softmax first
                arr = _softmax(arr)
            return float(np.max(arr))
    return None


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis of a 1-D array."""
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _iter_records(data) -> List[dict]:
    """Find the list of per-example records inside an arbitrarily nested JSON."""
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]

    if isinstance(data, dict):
        # Common container keys, in priority order.
        for key in (
            "predictions",
            "per_example",
            "examples",
            "results",
            "test_predictions",
            "fine_tuned_predictions",
            "samples",
            "rows",
        ):
            value = data.get(key)
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return [r for r in value if isinstance(r, dict)]
        # Last resort: the first list-of-dicts found at the top level.
        for value in data.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return [r for r in value if isinstance(r, dict)]
    return []


def load_from_json(path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load (confidences, correct) arrays from evaluation_results.json.

    Returns ``None`` if the file is missing or contains no usable per-example
    confidence + correctness data (signalling that we should recompute).
    """
    if not os.path.exists(path):
        print(f"[calibration] No JSON at '{path}'.")
        return None

    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[calibration] Could not parse '{path}': {exc}")
        return None

    records = _iter_records(data)
    if not records:
        print(
            f"[calibration] '{path}' has no per-example record list "
            "(only aggregate metrics?)."
        )
        return None

    confidences: List[float] = []
    correct: List[int] = []
    for record in records:
        conf = _coerce_confidence(record)
        hit = _coerce_correct(record)
        if conf is None or hit is None:
            continue
        # Confidence must look like a probability in [0, 1].
        if not (0.0 <= conf <= 1.0):
            continue
        confidences.append(conf)
        correct.append(hit)

    if not confidences:
        print(
            f"[calibration] '{path}' had records but no usable "
            "(confidence, correctness) pairs."
        )
        return None

    print(
        f"[calibration] Loaded {len(confidences)} per-example predictions "
        f"from '{path}'."
    )
    return np.asarray(confidences, dtype=float), np.asarray(correct, dtype=int)


# ---------------------------------------------------------------------------
# Recompute path (run the model over the exact test split)
# ---------------------------------------------------------------------------
def recompute_from_model(
    model_path: str, data_path: str, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the fine-tuned model over the test split to get confidences.

    Reproduces the train.py split exactly (stratified 70/15/15, given seed) so
    the test set here is the same one the model was evaluated on.
    """
    try:
        import pandas as pd
        import torch
        from sklearn.model_selection import train_test_split
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise SystemExit(
            "[calibration] Recompute needs torch + transformers + "
            f"scikit-learn + pandas: {exc}"
        )

    if not os.path.exists(model_path):
        raise SystemExit(
            f"[calibration] Model dir not found at '{model_path}'. Train first "
            "(scripts/train.py) or pass --input with a valid JSON."
        )
    if not os.path.exists(data_path):
        raise SystemExit(f"[calibration] Dataset not found at '{data_path}'.")

    # --- Load + clean the dataset (same rules as train.py) -----------------
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    # --- Reproduce the exact 70/15/15 stratified split ---------------------
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=seed, stratify=df["label"].tolist()
    )
    _val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["label"].tolist(),
    )
    test_df = test_df.reset_index(drop=True)
    print(f"[calibration] Recomputing over {len(test_df)} test examples.")

    # --- Load model + tokenizer --------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()

    texts = test_df["text"].tolist()
    true_ids = np.asarray([LABEL2ID[label] for label in test_df["label"]])

    confidences: List[float] = []
    pred_ids: List[int] = []
    batch_size = 16
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                truncation=True,
                padding="max_length",
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            confidences.extend(np.max(probs, axis=-1).tolist())
            pred_ids.extend(np.argmax(probs, axis=-1).tolist())

    pred_ids = np.asarray(pred_ids)
    correct = (pred_ids == true_ids).astype(int)
    return np.asarray(confidences, dtype=float), correct


# ---------------------------------------------------------------------------
# Calibration math
# ---------------------------------------------------------------------------
def compute_bins(
    confidences: np.ndarray, correct: np.ndarray, n_bins: int
) -> List[dict]:
    """Bin predictions by confidence into ``n_bins`` equal-width bins on [0, 1].

    Returns one dict per bin with: edges, count, mean confidence, accuracy, and
    the calibration gap (accuracy - mean confidence).
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: List[dict] = []
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        # Last bin is inclusive on the right so conf == 1.0 lands somewhere.
        if i == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)
        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(confidences[mask]))
            accuracy = float(np.mean(correct[mask]))
        else:
            mean_conf = float("nan")
            accuracy = float("nan")
        rows.append(
            {
                "low": float(low),
                "high": float(high),
                "count": count,
                "mean_conf": mean_conf,
                "accuracy": accuracy,
                "gap": (accuracy - mean_conf) if count > 0 else float("nan"),
            }
        )
    return rows


def expected_calibration_error(rows: List[dict], total: int) -> float:
    """Weighted average |accuracy - confidence| across non-empty bins (ECE)."""
    if total == 0:
        return float("nan")
    ece = 0.0
    for row in rows:
        if row["count"] > 0:
            ece += (row["count"] / total) * abs(row["gap"])
    return ece


def max_calibration_error(rows: List[dict]) -> float:
    """Largest per-bin |accuracy - confidence| over non-empty bins (MCE)."""
    gaps = [abs(row["gap"]) for row in rows if row["count"] > 0]
    return max(gaps) if gaps else float("nan")


def brier_score(confidences: np.ndarray, correct: np.ndarray) -> float:
    """Brier score for the top-class confidence vs. correctness (lower=better)."""
    return float(np.mean((confidences - correct) ** 2))


def monotonic_answer(rows: List[dict]) -> str:
    """Directly answer: is high-confidence more accurate than mid-confidence?

    Compares the empirical accuracy of predictions in the ~90% decile bin
    against the ~60% decile bin (falling back to the nearest populated bins).
    """

    def nearest_populated(target_low: float, target_high: float) -> Optional[dict]:
        # Prefer the exact decile; otherwise the closest non-empty bin by center.
        for row in rows:
            if row["count"] > 0 and row["low"] == target_low and row["high"] == target_high:
                return row
        target_center = (target_low + target_high) / 2.0
        populated = [r for r in rows if r["count"] > 0]
        if not populated:
            return None
        return min(
            populated,
            key=lambda r: abs(((r["low"] + r["high"]) / 2.0) - target_center),
        )

    bin90 = nearest_populated(0.9, 1.0)
    bin60 = nearest_populated(0.6, 0.7)

    if bin90 is None or bin60 is None:
        return (
            "Not enough populated bins to compare a 90%-confident prediction "
            "against a 60%-confident one."
        )

    acc90, acc60 = bin90["accuracy"], bin60["accuracy"]
    verdict = (
        "YES — confidence is meaningful"
        if acc90 > acc60
        else (
            "NO — higher confidence did NOT yield higher accuracy here"
            if acc90 < acc60
            else "TIED — the two confidence levels were equally accurate"
        )
    )
    return (
        f"Does a 90%-confident prediction beat a 60%-confident one?  {verdict}.\n"
        f"  ~90% bin [{bin90['low']:.2f}-{bin90['high']:.2f}]: "
        f"accuracy={acc90:.3f} over n={bin90['count']}\n"
        f"  ~60% bin [{bin60['low']:.2f}-{bin60['high']:.2f}]: "
        f"accuracy={acc60:.3f} over n={bin60['count']}"
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_reliability_table(
    rows: List[dict],
    confidences: np.ndarray,
    correct: np.ndarray,
    ece: float,
    mce: float,
    brier: float,
) -> None:
    """Print the reliability table + headline calibration metrics to stdout."""
    total = len(confidences)
    overall_acc = float(np.mean(correct)) if total else float("nan")
    overall_conf = float(np.mean(confidences)) if total else float("nan")

    print("\n" + "=" * 72)
    print("RELIABILITY TABLE — confidence deciles (test set)")
    print("=" * 72)
    header = (
        f"{'bin':>14} | {'count':>6} | {'mean_conf':>9} | "
        f"{'accuracy':>9} | {'gap (acc-conf)':>15}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        label = f"[{row['low']:.1f}, {row['high']:.1f}]"
        if row["count"] == 0:
            print(
                f"{label:>14} | {row['count']:>6} | {'--':>9} | "
                f"{'--':>9} | {'--':>15}"
            )
        else:
            print(
                f"{label:>14} | {row['count']:>6} | {row['mean_conf']:>9.3f} | "
                f"{row['accuracy']:>9.3f} | {row['gap']:>+15.3f}"
            )
    print("-" * len(header))
    print(
        f"{'OVERALL':>14} | {total:>6} | {overall_conf:>9.3f} | "
        f"{overall_acc:>9.3f} | {(overall_acc - overall_conf):>+15.3f}"
    )

    print("\n" + "=" * 72)
    print("CALIBRATION METRICS")
    print("=" * 72)
    print(f"  Expected Calibration Error (ECE): {ece:.4f}  (0 = perfect)")
    print(f"  Maximum  Calibration Error (MCE): {mce:.4f}  (worst bin gap)")
    print(f"  Brier score (top-class):          {brier:.4f}  (lower = better)")
    print(f"  Overall accuracy:                 {overall_acc:.4f}")
    print(f"  Overall mean confidence:          {overall_conf:.4f}")
    interp = (
        "overconfident (confidence > accuracy)"
        if overall_conf > overall_acc
        else "underconfident (accuracy > confidence)"
        if overall_conf < overall_acc
        else "well-matched on average"
    )
    print(f"  Aggregate tendency:               {interp}")

    print("\n" + "=" * 72)
    print("ANSWER")
    print("=" * 72)
    print(monotonic_answer(rows))
    print("=" * 72 + "\n")


def save_reliability_diagram(
    rows: List[dict],
    confidences: np.ndarray,
    correct: np.ndarray,
    ece: float,
    out_path: str,
) -> None:
    """Render and save the reliability diagram PNG."""
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    n_bins = len(rows)
    width = 1.0 / n_bins
    centers = np.asarray([(row["low"] + row["high"]) / 2.0 for row in rows])
    accuracies = np.asarray(
        [row["accuracy"] if row["count"] > 0 else np.nan for row in rows]
    )
    confs = np.asarray(
        [row["mean_conf"] if row["count"] > 0 else np.nan for row in rows]
    )
    counts = np.asarray([row["count"] for row in rows])

    fig, (ax_rel, ax_hist) = plt.subplots(
        2,
        1,
        figsize=(7.5, 8.5),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )

    # --- Reliability diagram (top) -----------------------------------------
    ax_rel.plot(
        [0, 1], [0, 1], "--", color="gray", linewidth=1.4,
        label="Perfect calibration (y = x)",
    )
    # Accuracy bars per bin.
    finite = ~np.isnan(accuracies)
    ax_rel.bar(
        centers[finite],
        accuracies[finite],
        width=width * 0.9,
        color="#4C72B0",
        edgecolor="black",
        linewidth=0.6,
        alpha=0.85,
        label="Empirical accuracy",
    )
    # Mean-confidence markers per bin (where the bin "thinks" it should land).
    ax_rel.scatter(
        centers[finite],
        confs[finite],
        color="#C44E52",
        zorder=5,
        s=36,
        label="Mean confidence",
    )

    ax_rel.set_xlim(0.0, 1.0)
    ax_rel.set_ylim(0.0, 1.0)
    ax_rel.set_ylabel("Accuracy")
    ax_rel.set_title(
        "TakeMeter — Reliability Diagram (confidence deciles)\n"
        f"ECE = {ece:.4f}   |   n = {int(np.sum(counts))} test predictions"
    )
    ax_rel.legend(loc="upper left", fontsize=9)
    ax_rel.grid(True, linestyle=":", alpha=0.4)

    # --- Count histogram (bottom) ------------------------------------------
    ax_hist.bar(
        centers,
        counts,
        width=width * 0.9,
        color="#55A868",
        edgecolor="black",
        linewidth=0.6,
        alpha=0.85,
    )
    ax_hist.set_xlim(0.0, 1.0)
    ax_hist.set_xlabel("Predicted confidence (softmax max)")
    ax_hist.set_ylabel("Count")
    ax_hist.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[calibration] Saved reliability diagram -> {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Load/recompute confidences, print the table, and save the diagram."""
    args = parse_args()

    if args.bins < 1:
        raise SystemExit("[calibration] --bins must be >= 1.")

    data: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if not args.recompute:
        data = load_from_json(args.input)

    if data is None:
        if not args.recompute:
            print(
                "[calibration] Falling back to recomputing from the model "
                f"('{args.model}')."
            )
        data = recompute_from_model(args.model, args.data, args.seed)

    confidences, correct = data
    if confidences.size == 0:
        raise SystemExit("[calibration] No predictions to analyze.")

    rows = compute_bins(confidences, correct, args.bins)
    total = int(confidences.size)
    ece = expected_calibration_error(rows, total)
    mce = max_calibration_error(rows)
    brier = brier_score(confidences, correct)

    print_reliability_table(rows, confidences, correct, ece, mce, brier)
    save_reliability_diagram(rows, confidences, correct, ece, args.out)


if __name__ == "__main__":
    sys.exit(main())
