#!/usr/bin/env python3
"""
TakeMeter — Dataset build orchestrator (documented + reproducible).

This script documents and reproduces, end to end, how
``data/takemeter_dataset.csv`` was assembled. It is the single source of truth
for the data-construction pipeline so a reviewer can re-run it and understand
every provenance decision.

------------------------------------------------------------------------------
WHY A SYNTHETIC-HEAVY CORPUS?
------------------------------------------------------------------------------
TakeMeter classifies *music-discourse quality* into three mutually-exclusive
labels — **argument**, **opinion**, **reaction** — drawn from the taxonomy in
the project spec. The distinctions are subtle (a falsifiable, load-bearing
musical claim vs. a bare taste verdict vs. terminal affect), and naturally
occurring Reddit posts are overwhelmingly "opinion"-shaped, with very few clean
"argument" exemplars and lots of off-topic noise. Scraping alone could not give
us a *balanced* set of crisp exemplars for each class. So the corpus is built in
four stages:

    1. SCRAPE     real r/LetsTalkMusic + r/indieheads text (public .json),
                  cleaned, deduped, length-filtered  ->  data/raw_scraped.csv
    2. SYNTHESIZE hand-authored exemplars per label, each written to sit
                  squarely inside one taxonomy bucket (and several written to
                  probe the hardest argument/opinion/reaction borders):
                      scripts/gen_synth_argument.py -> data/synth_argument.csv
                      scripts/gen_synth_opinion.py  -> data/synth_opinion.csv
                      scripts/gen_synth_reaction.py -> data/synth_reaction.csv
    3. ASSEMBLE   concatenate the per-label synthetic CSVs (+ any labeled
                  scraped rows), normalize to the locked schema
                  [text, label, notes, source], drop exact-duplicate text.
    4. BALANCE    down-sample each label to a common per-class cap so no class
                  dominates (keeps the set inside the validator's 20%-70% band),
                  shuffle with a fixed seed, and write
                  data/takemeter_dataset.csv.

The result is then gated by ``scripts/validate_dataset.py`` (exact schema,
>=200 rows, balanced labels, no dup/empty text). Training/eval consume ONLY the
final CSV.

------------------------------------------------------------------------------
PROVENANCE / SCHEMA
------------------------------------------------------------------------------
Final columns (locked, order matters):

    text    str   the post text (cleaned, single-line)
    label   str   one of: argument | opinion | reaction
    notes   str   freeform provenance note (e.g. "synthetic", "edge-case")
    source  str   "synthetic" for authored rows; subreddit name for scraped rows

The per-label synthetic generators emit [text, label, notes]; this orchestrator
adds the ``source`` column ("synthetic") when assembling. Scraped rows arrive as
[text, source] and must be hand-labeled before they can be merged (we keep that
step explicit and opt-in via --include-scraped, since unlabeled scrape output is
not training-ready).

------------------------------------------------------------------------------
REPRODUCE
------------------------------------------------------------------------------
    # (optional) refresh the raw scrape — network required, best-effort:
    python scripts/scrape_reddit.py

    # regenerate the per-label synthetic CSVs:
    python scripts/gen_synth_argument.py
    python scripts/gen_synth_opinion.py
    python scripts/gen_synth_reaction.py

    # assemble + balance into the final CSV, then validate:
    python scripts/build_dataset.py --per-class-cap 80 --seed 42
    python scripts/validate_dataset.py

This script is import-safe and ``py_compile``-clean; running it only touches the
output CSV.
"""

import argparse
import os
import subprocess
import sys

import pandas as pd

# ---------------------------------------------------------------------------
# Paths + locked config.
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")

FINAL_COLUMNS = ["text", "label", "notes", "source"]
LABELS = ["argument", "opinion", "reaction"]

# Per-label synthetic CSVs produced by the generator scripts.
SYNTH_FILES = {
    "argument": os.path.join(DATA_DIR, "synth_argument.csv"),
    "opinion": os.path.join(DATA_DIR, "synth_opinion.csv"),
    "reaction": os.path.join(DATA_DIR, "synth_reaction.csv"),
}

# Generator scripts (run by --regenerate), all under scripts/.
GENERATORS = [
    os.path.join(SCRIPTS_DIR, "gen_synth_argument.py"),
    os.path.join(SCRIPTS_DIR, "gen_synth_opinion.py"),
    os.path.join(SCRIPTS_DIR, "gen_synth_reaction.py"),
]

RAW_SCRAPED = os.path.join(DATA_DIR, "raw_scraped.csv")
# Multi-label set of deliberately HARD boundary cases (surface-resembles a
# neighbor class but labeled by the structural rule). Columns: text,label,notes.
HARD_FILE = os.path.join(DATA_DIR, "synth_hard.csv")
DEFAULT_OUT = os.path.join(DATA_DIR, "takemeter_dataset.csv")


# ---------------------------------------------------------------------------
# Stage 1 (optional): scrape + regenerate synthetic exemplars.
# ---------------------------------------------------------------------------
def regenerate_synthetic():
    """Re-run each per-label generator so the synth_*.csv files are fresh.

    Best-effort: a missing generator is reported but does not abort the build,
    since the previously-generated CSVs may already exist on disk.
    """
    for script in GENERATORS:
        if not os.path.exists(script):
            print(f"[build] skip (missing generator): {script}")
            continue
        print(f"[build] regenerating via: {script}")
        subprocess.run([sys.executable, script], check=True, cwd=PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Stage 2: load + normalize one labeled synthetic CSV.
# ---------------------------------------------------------------------------
def load_synth(path, label):
    """Load a [text, label, notes] synthetic CSV and normalize to FINAL_COLUMNS.

    Adds the ``source='synthetic'`` column and a ``notes`` default if absent.
    The ``label`` argument is authoritative (defends against a stray label
    column value).
    """
    if not os.path.exists(path):
        print(f"[build] WARNING: missing synthetic file for '{label}': {path}")
        return pd.DataFrame(columns=FINAL_COLUMNS)

    df = pd.read_csv(path)
    if "text" not in df.columns:
        raise ValueError(f"{path} has no 'text' column.")

    out = pd.DataFrame()
    out["text"] = df["text"].astype(str)
    out["label"] = label
    out["notes"] = df["notes"].astype(str) if "notes" in df.columns else "synthetic"
    out["source"] = df["source"].astype(str) if "source" in df.columns else "synthetic"
    return out[FINAL_COLUMNS]


def load_mixed_synth(path):
    """Load a multi-label synthetic CSV [text, label, notes] and normalize.

    Used for the hard-boundary set, which (unlike the per-label files) carries
    rows of all three labels in one file. Rows whose label is outside the
    taxonomy are dropped. ``source`` is set to 'synthetic'.
    """
    if not os.path.exists(path):
        print(f"[build] no hard-cases file at {path} (skipping).")
        return pd.DataFrame(columns=FINAL_COLUMNS)

    df = pd.read_csv(path)
    for col in ("text", "label"):
        if col not in df.columns:
            raise ValueError(f"{path} has no '{col}' column.")

    df = df.copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(LABELS)]
    if df.empty:
        print(f"[build] {path} has no in-taxonomy rows (skipping).")
        return pd.DataFrame(columns=FINAL_COLUMNS)

    out = pd.DataFrame()
    out["text"] = df["text"].astype(str)
    out["label"] = df["label"]
    out["notes"] = df["notes"].astype(str) if "notes" in df.columns else "synthetic-hard"
    out["source"] = "synthetic"
    return out[FINAL_COLUMNS]


def load_labeled_scraped(path):
    """Load scraped rows ONLY if they already carry a valid taxonomy label.

    Fresh scrape output (scripts/scrape_reddit.py) is [text, source] with no label and
    is therefore not training-ready; such rows are skipped with a notice. If a
    curator has added a 'label' column with in-taxonomy values, those rows are
    folded in with their subreddit preserved as ``source``.
    """
    if not os.path.exists(path):
        print(f"[build] no scraped file at {path} (skipping).")
        return pd.DataFrame(columns=FINAL_COLUMNS)

    df = pd.read_csv(path)
    if "label" not in df.columns:
        print(
            f"[build] {path} is unlabeled scrape output — skipping "
            "(hand-label before merging)."
        )
        return pd.DataFrame(columns=FINAL_COLUMNS)

    df = df.copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(LABELS)]
    if df.empty:
        print(f"[build] {path} has no in-taxonomy labeled rows (skipping).")
        return pd.DataFrame(columns=FINAL_COLUMNS)

    out = pd.DataFrame()
    out["text"] = df["text"].astype(str)
    out["label"] = df["label"]
    out["notes"] = df["notes"].astype(str) if "notes" in df.columns else "scraped"
    out["source"] = df["source"].astype(str) if "source" in df.columns else "reddit"
    return out[FINAL_COLUMNS]


# ---------------------------------------------------------------------------
# Stage 3 + 4: assemble, dedup, balance, shuffle, write.
# ---------------------------------------------------------------------------
def assemble(include_scraped):
    """Concatenate all per-label sources into one frame (pre-balance)."""
    frames = [load_synth(SYNTH_FILES[label], label) for label in LABELS]
    frames.append(load_mixed_synth(HARD_FILE))
    if include_scraped:
        frames.append(load_labeled_scraped(RAW_SCRAPED))

    combined = pd.concat(frames, ignore_index=True)

    # Drop empty/whitespace text and exact-duplicate text (keep first).
    combined = combined[combined["text"].astype(str).str.strip() != ""]
    before = len(combined)
    combined = combined.drop_duplicates(subset=["text"], keep="first").reset_index(
        drop=True
    )
    removed = before - len(combined)
    if removed:
        print(f"[build] removed {removed} exact-duplicate text row(s).")
    return combined


def balance(df, per_class_cap, seed):
    """Down-sample each label to at most ``per_class_cap`` rows, then shuffle.

    Using a common cap keeps the three classes equal-sized (the natural way to
    stay inside the validator's 20%-70% band). If a class has fewer than the cap
    it is taken in full (the build then prints a warning so the imbalance is
    visible). ``seed`` makes the sampling + shuffle deterministic.
    """
    pieces = []
    for label in LABELS:
        sub = df[df["label"] == label]
        n = len(sub)
        if n == 0:
            print(f"[build] WARNING: zero rows for label '{label}'.")
            continue
        if n > per_class_cap:
            sub = sub.sample(n=per_class_cap, random_state=seed)
        elif n < per_class_cap:
            print(
                f"[build] note: '{label}' has only {n} rows (< cap {per_class_cap})."
            )
        pieces.append(sub)

    balanced = pd.concat(pieces, ignore_index=True)
    # Deterministic shuffle so row order doesn't encode the label blocks.
    balanced = balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return balanced[FINAL_COLUMNS]


def build(out_path, per_class_cap, seed, include_scraped, regenerate):
    """Run the full pipeline and write the final CSV. Returns the DataFrame."""
    if regenerate:
        regenerate_synthetic()

    combined = assemble(include_scraped=include_scraped)
    print(f"[build] assembled {len(combined)} unique rows pre-balance.")
    print("[build] pre-balance label counts:")
    for label, count in combined["label"].value_counts().items():
        print(f"          {label:>10}: {count}")

    final = balance(combined, per_class_cap=per_class_cap, seed=seed)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    final.to_csv(out_path, index=False)

    print(f"[build] wrote {len(final)} rows -> {out_path}")
    print("[build] final label counts:")
    for label, count in final["label"].value_counts().items():
        print(f"          {label:>10}: {count}")
    return final


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Assemble + balance the TakeMeter dataset from synthetic "
        "(and optionally labeled-scraped) sources."
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"Output CSV path (default: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--per-class-cap",
        type=int,
        default=80,
        help="Max rows kept per label after balancing (default: 80).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling + shuffle (default: 42).",
    )
    parser.add_argument(
        "--include-scraped",
        action="store_true",
        help="Fold in labeled rows from data/raw_scraped.csv (if any).",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Re-run the per-label synthetic generators before assembling.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        build(
            out_path=args.out,
            per_class_cap=args.per_class_cap,
            seed=args.seed,
            include_scraped=args.include_scraped,
            regenerate=args.regenerate,
        )
    except Exception as exc:  # surface a clean failure to the shell
        print(f"[build] FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
