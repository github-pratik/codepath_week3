#!/usr/bin/env python3
"""
TakeMeter — Dataset validator.

Loads the single CSV the pipeline ingests (data/takemeter_dataset.csv) and runs
a battery of hard assertions so a broken dataset can never silently flow into
training/evaluation. On the first failed check it raises ``DatasetValidationError``
with a clear message; the ``__main__`` guard turns that into ``sys.exit(1)``.
A clean dataset prints its label distribution and exits 0.

The checks are intentionally exposed as a function (``validate_dataset`` /
``run_checks``) so tests can import and exercise them against both the real CSV
and tiny in-memory frames.

Locked taxonomy (order is load-bearing elsewhere, but order does not matter for
validation — only the *set* of labels does):

    argument, opinion, reaction

Rules enforced:
  * schema columns are EXACTLY [text, label, notes, source] (names + order)
  * at least MIN_ROWS (200) rows
  * every label is a member of the locked taxonomy
  * no single label exceeds MAX_LABEL_FRACTION (70%) of the data
  * every label present is at least MIN_LABEL_FRACTION (20%) of the data
  * no exact-duplicate text values
  * no null / empty (whitespace-only) text or label values

Runnable today with nothing but pandas:

    python scripts/validate_dataset.py
    python scripts/validate_dataset.py --data data/takemeter_dataset.csv
"""

import argparse
import os
import sys

import pandas as pd

# ---------------------------------------------------------------------------
# Locked configuration.
# ---------------------------------------------------------------------------
EXPECTED_COLUMNS = ["text", "label", "notes", "source"]
LABELS = ["argument", "opinion", "reaction"]
LABEL_SET = set(LABELS)

MIN_ROWS = 200
MAX_LABEL_FRACTION = 0.70  # no single label may exceed this share
MIN_LABEL_FRACTION = 0.20  # every label must be at least this share

DEFAULT_DATA_PATH = "data/takemeter_dataset.csv"


class DatasetValidationError(AssertionError):
    """Raised when the dataset fails any validation check."""


def _fail(message):
    """Uniformly raise a validation error (keeps call sites terse)."""
    raise DatasetValidationError(message)


def label_distribution(df):
    """Return an ordered dict-ish list of (label, count, fraction) tuples.

    Uses the actual rows in ``df`` (not the locked taxonomy) so that unexpected
    labels still show up in the printout for debugging.
    """
    n = len(df)
    counts = df["label"].value_counts()
    dist = []
    for label, count in counts.items():
        frac = (count / n) if n else 0.0
        dist.append((label, int(count), float(frac)))
    return dist


def format_distribution(df):
    """Human-readable multi-line distribution string."""
    n = len(df)
    lines = [f"Label distribution (n={n}):"]
    for label, count, frac in label_distribution(df):
        lines.append(f"  {str(label):>10}: {count:4d}  ({frac:6.1%})")
    return "\n".join(lines)


def run_checks(df):
    """Run every validation assertion against ``df`` (a pandas DataFrame).

    Raises ``DatasetValidationError`` on the first failure with an explicit,
    actionable message. Returns the label-distribution list on success so
    callers can print or inspect it.
    """
    if df is None:
        _fail("DataFrame is None — nothing to validate.")

    # --- schema: exact columns, exact order --------------------------------
    actual_columns = list(df.columns)
    if actual_columns != EXPECTED_COLUMNS:
        _fail(
            "Schema mismatch. Expected columns "
            f"{EXPECTED_COLUMNS} but got {actual_columns}."
        )

    # --- row count ----------------------------------------------------------
    n = len(df)
    if n < MIN_ROWS:
        _fail(f"Too few rows: {n} (need at least {MIN_ROWS}).")

    # --- null / empty text or label ----------------------------------------
    for col in ("text", "label"):
        if df[col].isna().any():
            bad = int(df[col].isna().sum())
            _fail(f"Column '{col}' has {bad} null value(s); none are allowed.")
        # Whitespace-only / empty strings are also disallowed.
        as_str = df[col].astype(str)
        empties = as_str.str.strip().eq("")
        if empties.any():
            bad = int(empties.sum())
            _fail(
                f"Column '{col}' has {bad} empty/whitespace-only value(s); "
                "none are allowed."
            )

    # Normalize labels for membership + balance checks (case/space tolerant).
    norm_labels = df["label"].astype(str).str.strip().str.lower()

    # --- labels are a subset of the locked taxonomy ------------------------
    present = set(norm_labels.unique())
    unknown = sorted(present - LABEL_SET)
    if unknown:
        _fail(
            f"Found label(s) outside the locked taxonomy: {unknown}. "
            f"Allowed labels: {sorted(LABEL_SET)}."
        )

    # --- exact-duplicate text ----------------------------------------------
    dup_mask = df["text"].astype(str).duplicated(keep=False)
    if dup_mask.any():
        dup_count = int(df["text"].astype(str).duplicated(keep="first").sum())
        sample = df.loc[dup_mask, "text"].astype(str).iloc[0]
        preview = (sample[:80] + "…") if len(sample) > 80 else sample
        _fail(
            f"Found {dup_count} exact-duplicate text row(s); "
            f"texts must be unique. Example duplicate: {preview!r}"
        )

    # --- per-label balance --------------------------------------------------
    counts = norm_labels.value_counts()
    for label, count in counts.items():
        frac = count / n
        if frac > MAX_LABEL_FRACTION:
            _fail(
                f"Label '{label}' is {frac:.1%} of the data, exceeding the "
                f"{MAX_LABEL_FRACTION:.0%} maximum (count={count}, n={n})."
            )
        if frac < MIN_LABEL_FRACTION:
            _fail(
                f"Label '{label}' is only {frac:.1%} of the data, below the "
                f"{MIN_LABEL_FRACTION:.0%} minimum (count={count}, n={n})."
            )

    return label_distribution(df)


def validate_dataset(data_path=DEFAULT_DATA_PATH):
    """Load ``data_path`` and validate it end-to-end.

    Returns the loaded DataFrame on success (so callers/tests can reuse it).
    Raises ``DatasetValidationError`` on any failed check, or a plain
    ``FileNotFoundError`` if the CSV is missing.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    run_checks(df)
    return df


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate the TakeMeter dataset CSV against the locked schema/balance rules."
    )
    parser.add_argument(
        "--data",
        default=DEFAULT_DATA_PATH,
        help=f"Path to the dataset CSV (default: {DEFAULT_DATA_PATH}).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        df = validate_dataset(args.data)
    except FileNotFoundError as exc:
        print(f"[validate] FAIL: {exc}", file=sys.stderr)
        return 1
    except DatasetValidationError as exc:
        print(f"[validate] FAIL: {exc}", file=sys.stderr)
        return 1

    print(f"[validate] OK: {args.data}")
    print(format_distribution(df))
    print(f"[validate] PASS — {len(df)} rows, all checks green.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
