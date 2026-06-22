#!/usr/bin/env python3
"""
TakeMeter — Groq zero-shot baseline runner (local).

Runs the `llama-3.3-70b-versatile` zero-shot classifier (see baseline_groq.py)
over the SAME held-out test split the fine-tuned model is evaluated on, computes
the same metrics, and merges them into the ``baseline`` slot of
``outputs/evaluation_results.json`` so the file holds a true side-by-side
comparison on identical rows.

The test split is reconstructed via evaluate.load_test_split (which mirrors
train.py's two-stage stratified 70/15/15 split, random_state=42) so the baseline
and the fine-tuned model are scored on exactly the same posts — no leakage, no
mismatch.

Usage:
    python scripts/run_baseline.py
    python scripts/run_baseline.py --data data/takemeter_dataset.csv \\
        --outputs outputs
"""

import argparse
import json
import os
import sys

# Make sibling modules importable whether run from repo root or scripts/.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluate as ev  # noqa: E402  (load_test_split, compute_metrics, LABELS, LABEL2ID, ID2LABEL)
import baseline_groq  # noqa: E402  (classify_batch, MODEL)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Groq zero-shot baseline on the held-out test split "
        "and merge results into evaluation_results.json."
    )
    parser.add_argument("--data", default="data/takemeter_dataset.csv")
    parser.add_argument("--outputs", default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load .env (the GROQ_API_KEY lives there; never committed).
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    # 1. Same test rows as evaluate.py / train.py.
    test_df = ev.load_test_split(args.data)
    texts = test_df["text"].tolist()
    y_true_ids = [ev.LABEL2ID[lbl] for lbl in test_df["label"].tolist()]
    print(f"[baseline] Test examples: {len(texts)} (model: {baseline_groq.MODEL})")

    # 2. Zero-shot classify every test post.
    try:
        raw_preds = baseline_groq.classify_batch(texts)
    except Exception as exc:  # surface a clean failure (e.g. missing/invalid key)
        sys.exit(f"[baseline] Groq call failed: {type(exc).__name__}: {exc}")

    # 3. Parse + align. Unparseable responses (None / off-taxonomy) are flagged
    #    and excluded from metric arrays so they don't distort precision/recall.
    paired_true, paired_pred, wrong = [], [], []
    unparseable = 0
    for text, true_id, pred_label in zip(texts, y_true_ids, raw_preds):
        if pred_label not in ev.LABEL2ID:
            unparseable += 1
            continue
        pred_id = ev.LABEL2ID[pred_label]
        paired_true.append(true_id)
        paired_pred.append(pred_id)
        if true_id != pred_id:
            wrong.append(
                {
                    "text": text,
                    "true": ev.ID2LABEL[true_id],
                    "pred": ev.ID2LABEL[pred_id],
                }
            )

    if not paired_true:
        sys.exit("[baseline] No parseable predictions — check the prompt / API key.")

    metrics, _cm = ev.compute_metrics(paired_true, paired_pred)
    print(f"[baseline] Accuracy: {metrics['accuracy']:.4f} "
          f"(macro-F1 {metrics['macro_avg']['f1']:.4f}), "
          f"unparseable: {unparseable}/{len(texts)}")

    # 4. Merge into evaluation_results.json's baseline slot.
    results_path = os.path.join(args.outputs, "evaluation_results.json")
    if not os.path.exists(results_path):
        sys.exit(
            f"[baseline] {results_path} not found — run scripts/evaluate.py first "
            "so the fine-tuned results + baseline slot exist."
        )
    with open(results_path, encoding="utf-8") as fh:
        results = json.load(fh)

    results["baseline"] = {
        "model": baseline_groq.MODEL,
        "method": "zero-shot prompt (Groq)",
        "accuracy": metrics["accuracy"],
        "per_class": metrics["per_class"],
        "macro_avg": metrics["macro_avg"],
        "weighted_avg": metrics["weighted_avg"],
        "confusion_matrix": metrics["confusion_matrix"],
        "labels": metrics["labels"],
        "num_test_examples": metrics["num_test_examples"],
        "unparseable_count": unparseable,
        "wrong_examples": wrong,
    }

    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"[baseline] Merged baseline metrics -> {results_path}")


if __name__ == "__main__":
    main()
