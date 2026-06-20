#!/usr/bin/env python3
"""
Tests for scripts/validate_dataset.py.

Runs with nothing but pandas + pytest:

    pytest tests/test_validate_dataset.py

Covers:
  * the REAL dataset CSV passes every check
  * a tiny, deliberately imbalanced in-memory frame is REJECTED
  * a few targeted negative cases (schema, duplicates, empty values)
  * the balance helper returns a sane distribution
"""

import os
import sys

import pandas as pd
import pytest

# Make scripts/ importable regardless of where pytest is invoked from.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
_SCRIPTS_DIR = os.path.join(_PROJECT_ROOT, "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import validate_dataset as vd  # noqa: E402

REAL_CSV = os.path.join(_PROJECT_ROOT, "data", "takemeter_dataset.csv")


def _balanced_frame(per_label=80):
    """Build a valid, balanced frame with the exact locked schema."""
    rows = []
    for label in vd.LABELS:
        for i in range(per_label):
            rows.append(
                {
                    "text": f"{label} sample number {i} with unique words {i*7}",
                    "label": label,
                    "notes": "synthetic",
                    "source": "synthetic",
                }
            )
    return pd.DataFrame(rows, columns=vd.EXPECTED_COLUMNS)


# ---------------------------------------------------------------------------
# Real dataset
# ---------------------------------------------------------------------------
def test_real_dataset_passes():
    """The shipped dataset CSV must satisfy every validation rule."""
    assert os.path.exists(REAL_CSV), f"Missing dataset: {REAL_CSV}"
    df = vd.validate_dataset(REAL_CSV)  # raises on failure
    # Sanity: returned frame matches the locked schema.
    assert list(df.columns) == vd.EXPECTED_COLUMNS
    assert len(df) >= vd.MIN_ROWS


def test_run_checks_on_synthetic_balanced_frame():
    """A hand-built balanced frame should pass run_checks cleanly."""
    df = _balanced_frame(per_label=80)
    dist = vd.run_checks(df)
    # Three labels, each at one third (well within the 20%-70% band).
    assert len(dist) == 3
    for _label, _count, frac in dist:
        assert 0.20 <= frac <= 0.70


# ---------------------------------------------------------------------------
# The required negative case: a tiny imbalanced frame must be REJECTED
# ---------------------------------------------------------------------------
def test_imbalanced_frame_is_rejected():
    """
    A tiny frame dominated by one label (and starving the others) violates both
    the 70% max and the 20% min balance rules, so it must be rejected.
    """
    rows = []
    # 18 'argument' rows ...
    for i in range(18):
        rows.append(
            {
                "text": f"argument heavy row {i}",
                "label": "argument",
                "notes": "n",
                "source": "s",
            }
        )
    # ... plus 1 'opinion' and 1 'reaction' (each ~5%, argument ~90%).
    rows.append({"text": "lone opinion", "label": "opinion", "notes": "n", "source": "s"})
    rows.append({"text": "lone reaction", "label": "reaction", "notes": "n", "source": "s"})
    df = pd.DataFrame(rows, columns=vd.EXPECTED_COLUMNS)

    with pytest.raises(vd.DatasetValidationError):
        vd.run_checks(df)


# ---------------------------------------------------------------------------
# Targeted negative cases
# ---------------------------------------------------------------------------
def test_wrong_schema_is_rejected():
    df = pd.DataFrame(
        {"text": ["a"], "label": ["argument"], "extra": ["x"]}
    )
    with pytest.raises(vd.DatasetValidationError):
        vd.run_checks(df)


def test_unknown_label_is_rejected():
    df = _balanced_frame(per_label=70)
    df.loc[0, "label"] = "shitpost"  # not in taxonomy
    with pytest.raises(vd.DatasetValidationError):
        vd.run_checks(df)


def test_duplicate_text_is_rejected():
    df = _balanced_frame(per_label=70)
    # Force an exact-duplicate text across two rows.
    df.loc[1, "text"] = df.loc[0, "text"]
    with pytest.raises(vd.DatasetValidationError):
        vd.run_checks(df)


def test_empty_text_is_rejected():
    df = _balanced_frame(per_label=70)
    df.loc[0, "text"] = "   "  # whitespace-only
    with pytest.raises(vd.DatasetValidationError):
        vd.run_checks(df)


def test_too_few_rows_is_rejected():
    df = _balanced_frame(per_label=10)  # 30 rows < MIN_ROWS
    with pytest.raises(vd.DatasetValidationError):
        vd.run_checks(df)


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        vd.validate_dataset("data/does_not_exist_takemeter.csv")
