#!/usr/bin/env python3
"""
TakeMeter — README metrics backfiller.

Reads ``outputs/evaluation_results.json`` (produced by scripts/evaluate.py, with
the Groq baseline slot filled in) and replaces the BACKFILL placeholder blocks
in ``README.md`` with real, rendered Markdown:

    * a headline accuracy line for both models (fine-tuned DistilBERT vs. the
      Groq llama-3.3-70b-versatile zero-shot baseline)
    * a per-class precision/recall/F1 table for EACH model
    * a confusion-matrix Markdown table (fine-tuned, rows=true / cols=pred)
    * a sample-classifications table drawn from the recorded wrong predictions
      (falls back gracefully if none were recorded)

------------------------------------------------------------------------------
HOW PLACEHOLDERS WORK
------------------------------------------------------------------------------
In README.md, wrap each region you want auto-filled in a matched HTML-comment
pair carrying a block name, e.g.:

    <!-- BACKFILL:accuracy -->
    (anything here is replaced)
    <!-- /BACKFILL:accuracy -->

Supported block names:

    accuracy          headline accuracy for both models
    per_class         per-class tables for both models
    confusion_matrix  fine-tuned confusion-matrix table
    samples           sample classifications table

The comment markers are preserved (so the script is idempotent and re-runnable);
only the content BETWEEN each matched pair is swapped.

------------------------------------------------------------------------------
USAGE
------------------------------------------------------------------------------
    python scripts/backfill_readme.py
    python scripts/backfill_readme.py \\
        --results outputs/evaluation_results.json \\
        --readme README.md

``py_compile``-clean; depends only on the standard library.
"""

import argparse
import json
import os
import re
import sys

LABELS = ["argument", "opinion", "reaction"]


# ---------------------------------------------------------------------------
# Small Markdown helpers.
# ---------------------------------------------------------------------------
def _fmt_pct(x):
    """Format a 0..1 float as a percentage string, or n/a if missing."""
    if x is None:
        return "n/a"
    try:
        return f"{float(x) * 100:.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_num(x, places=3):
    if x is None:
        return "n/a"
    try:
        return f"{float(x):.{places}f}"
    except (TypeError, ValueError):
        return "n/a"


def _per_class_table(per_class, title):
    """Render a per-class P/R/F1 table for one model."""
    lines = [
        f"**{title}**",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "| --- | --- | --- | --- | --- |",
    ]
    if not per_class:
        lines.append("| _(metrics unavailable)_ | n/a | n/a | n/a | n/a |")
        return "\n".join(lines)

    for label in LABELS:
        pc = per_class.get(label, {})
        lines.append(
            f"| {label} | {_fmt_num(pc.get('precision'))} | "
            f"{_fmt_num(pc.get('recall'))} | {_fmt_num(pc.get('f1'))} | "
            f"{pc.get('support', 'n/a')} |"
        )
    return "\n".join(lines)


def _confusion_table(cm, labels):
    """Render a confusion matrix (rows=true, cols=pred) as a Markdown table."""
    if not cm:
        return "_(confusion matrix unavailable)_"

    header = "| true \\ pred | " + " | ".join(labels) + " |"
    sep = "| --- | " + " | ".join(["---"] * len(labels)) + " |"
    rows = [header, sep]
    for i, label in enumerate(labels):
        try:
            cells = " | ".join(str(int(v)) for v in cm[i])
        except (IndexError, TypeError, ValueError):
            cells = " | ".join(["n/a"] * len(labels))
        rows.append(f"| **{label}** | {cells} |")
    return "\n".join(rows)


def _truncate(text, limit=120):
    text = " ".join(str(text).split())
    return (text[: limit - 1] + "…") if len(text) > limit else text


def _samples_table(wrong_predictions, limit=8):
    """Render a sample-classifications table from recorded wrong predictions."""
    lines = [
        "| Text | True | Predicted | Confidence |",
        "| --- | --- | --- | --- |",
    ]
    if not wrong_predictions:
        lines.append("| _(no misclassifications recorded — perfect on test set)_ | — | — | — |")
        return "\n".join(lines)

    for row in wrong_predictions[:limit]:
        text = _truncate(row.get("text", ""))
        # Escape pipes so the table doesn't break.
        text = text.replace("|", "\\|")
        conf = row.get("confidence")
        conf_str = f"{float(conf):.2f}" if conf is not None else "n/a"
        lines.append(
            f"| {text} | {row.get('true', '?')} | {row.get('pred', '?')} | {conf_str} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Block builders.
# ---------------------------------------------------------------------------
def build_blocks(results):
    """Map block-name -> rendered Markdown content from the results JSON."""
    fine = results.get("fine_tuned", {}) or {}
    # The evaluate/notebook step writes the baseline under one of these keys.
    base = (
        results.get("baseline")
        or results.get("baseline_groq_zero_shot")
        or results.get("baseline_groq")
        or {}
    )
    labels = results.get("labels", LABELS) or LABELS

    base_model = base.get("model", "llama-3.3-70b-versatile")

    accuracy = "\n".join(
        [
            "| Model | Method | Accuracy |",
            "| --- | --- | --- |",
            f"| Fine-tuned DistilBERT | supervised fine-tune | "
            f"{_fmt_pct(fine.get('accuracy'))} |",
            f"| {base_model} | zero-shot prompt (Groq) | "
            f"{_fmt_pct(base.get('accuracy'))} |",
        ]
    )

    per_class = (
        _per_class_table(fine.get("per_class"), "Fine-tuned DistilBERT")
        + "\n\n"
        + _per_class_table(base.get("per_class"), f"{base_model} (zero-shot baseline)")
    )

    confusion_matrix = _confusion_table(fine.get("confusion_matrix"), labels)

    # Prefer the mixed sample set (a few correct + any wrong, with confidences);
    # fall back to the misclassification list (top-level or under fine_tuned).
    samples = _samples_table(
        results.get("sample_classifications")
        or results.get("wrong_predictions")
        or fine.get("wrong_examples")
    )

    return {
        "accuracy": accuracy,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix,
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# README rewriting.
# ---------------------------------------------------------------------------
def replace_block(readme_text, block_name, content):
    """Swap the content between a matched BACKFILL comment pair.

    Markers are preserved so the operation is idempotent. Returns
    (new_text, replaced: bool).
    """
    open_marker = f"<!-- BACKFILL:{block_name} -->"
    close_marker = f"<!-- /BACKFILL:{block_name} -->"

    pattern = re.compile(
        re.escape(open_marker) + r".*?" + re.escape(close_marker),
        flags=re.DOTALL,
    )
    replacement = f"{open_marker}\n\n{content}\n\n{close_marker}"

    new_text, n = pattern.subn(lambda _m: replacement, readme_text)
    return new_text, (n > 0)


def backfill(results_path, readme_path):
    """Load results, rewrite README placeholders in place. Returns count filled."""
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Results JSON not found: {results_path}")
    if not os.path.exists(readme_path):
        raise FileNotFoundError(f"README not found: {readme_path}")

    with open(results_path, "r", encoding="utf-8") as fh:
        results = json.load(fh)

    with open(readme_path, "r", encoding="utf-8") as fh:
        readme_text = fh.read()

    blocks = build_blocks(results)

    filled = 0
    missing = []
    for name, content in blocks.items():
        readme_text, did = replace_block(readme_text, name, content)
        if did:
            filled += 1
            print(f"[backfill] filled block: {name}")
        else:
            missing.append(name)

    if missing:
        print(
            "[backfill] note: no placeholder found for "
            + ", ".join(missing)
            + " (add <!-- BACKFILL:<name> --> ... <!-- /BACKFILL:<name> --> to enable)."
        )

    with open(readme_path, "w", encoding="utf-8") as fh:
        fh.write(readme_text)

    return filled


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Backfill README.md BACKFILL blocks with real metrics from "
        "outputs/evaluation_results.json."
    )
    parser.add_argument(
        "--results",
        default="outputs/evaluation_results.json",
        help="Path to evaluation_results.json (default: outputs/evaluation_results.json).",
    )
    parser.add_argument(
        "--readme",
        default="README.md",
        help="Path to the README to rewrite (default: README.md).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        filled = backfill(args.results, args.readme)
    except FileNotFoundError as exc:
        print(f"[backfill] FAIL: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"[backfill] FAIL: invalid JSON in results file: {exc}", file=sys.stderr)
        return 1

    if filled == 0:
        print(
            "[backfill] WARNING: no BACKFILL placeholders were found in the README.",
            file=sys.stderr,
        )
        return 1

    print(f"[backfill] done — {filled} block(s) updated in {args.readme}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
