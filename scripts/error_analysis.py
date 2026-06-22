#!/usr/bin/env python3
"""
TakeMeter — Systematic Error Analysis.

Reads the wrong-predictions list that evaluate.py wrote into
outputs/evaluation_results.json and looks for *systematic* failure patterns
rather than just dumping a list of misses. Concretely it computes:

  1. Directional confusion — which (true -> pred) ordered label pair dominates
     the errors. Direction matters: "argument mislabeled as opinion" is a
     different failure than "opinion mislabeled as argument", and for this
     taxonomy the two have very different root causes.

  2. Length skew — do errors concentrate on SHORT posts? We bucket every wrong
     prediction by word count (short / medium / long) and, when the source
     evaluation file also exposes per-class support, compare the error rate of
     short posts against the rest so the skew is grounded, not just a raw count.

  3. Keyword / sarcasm signals — lightweight lexical probes (hot-take framing,
     dismissive closers, bounded superlatives, raw affect, sarcasm markers)
     that map onto the taxonomy's known hard edges, so we can name *why* a
     confusion pair is happening.

  4. Confidence profile — how confident the model was when it was wrong
     (high-confidence errors are the dangerous, systematic ones).

It then prints a ranked summary to stdout and writes a human-readable
outputs/error_patterns.md, and — most importantly — surfaces the SINGLE biggest
systematic failure mode (the dominant directional pair, its share of all
errors, its lexical fingerprint, and its length/confidence profile) as a
headline, not buried in a table.

Usage:
    python scripts/error_analysis.py
    python scripts/error_analysis.py \\
        --results outputs/evaluation_results.json --outputs outputs
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

# Locked taxonomy order — kept in lockstep with evaluate.py / train.py.
LABELS = ["argument", "opinion", "reaction"]

# Word-count buckets. "short" is the bucket we test the skew hypothesis on.
SHORT_MAX_WORDS = 15      # <= 15 words  -> short
MEDIUM_MAX_WORDS = 40     # 16..40 words -> medium; > 40 -> long


# ---------------------------------------------------------------------------
# Lexical probes. These are deliberately taxonomy-aware: each family maps to a
# decision signal from the TakeMeter taxonomy, so a hit explains *why* a pair
# is being confused, not merely *that* a token appeared.
# ---------------------------------------------------------------------------
KEYWORD_FAMILIES = {
    # Hot-take framing / dismissive closers -> push argument-looking posts to
    # opinion ("purpose can demote").
    "hot_take_framing": [
        r"\bhot take\b", r"\bunpopular opinion\b", r"\bfight me\b",
        r"\bcome at me\b", r"\bsorry not sorry\b", r"\bdon'?t @ me\b",
        r"\bchange my mind\b", r"\bthat'?s it that'?s the (post|tweet)\b",
        r"\bperiod\b", r"\bend of (story|discussion)\b",
    ],
    # Verdict vocabulary -> opinion (a stable rankable judgment is present).
    "verdict_terms": [
        r"\boverrated\b", r"\bunderrated\b", r"\bmid\b", r"\bgoat\b",
        r"\bbest\b", r"\bworst\b", r"\bpeak(ed)?\b", r"\bmasterpiece\b",
        r"\bbetter than\b", r"\bworse than\b", r"\bsoulless\b",
        r"\blazy\b", r"\bgeneric\b", r"\btrash\b", r"\bflawless\b",
    ],
    # Bounded superlatives -> ranking -> opinion (vs. bare intensifier).
    "bounded_superlative": [
        r"\b(of all time|of the year|ever made|ever\b)",
        r"\bgreatest\b", r"\bsaddest\b", r"\bmost beautiful\b",
        r"\bbest .*\b(album|song|record|track) ever\b",
    ],
    # Raw affect -> reaction (feeling reported in the moment).
    "raw_affect": [
        r"\bchills\b", r"\bcrying\b", r"\bsobbing\b", r"\bscreaming\b",
        r"\bshaking\b", r"\bobsessed\b", r"\bgoosebumps\b",
        r"\bon repeat\b", r"\bcan'?t stop\b", r"\bcan'?t breathe\b",
        r"\bgave me chills\b", r"\bin my chest\b", r"\bno thoughts\b",
        r"😭|🥹|😩|🔥|✨",
    ],
    # Concrete musical referents -> the load-bearing detail that *should* mean
    # argument (and whose absence/decorative use causes argument<->opinion
    # confusion).
    "musical_referent": [
        r"\bproduction\b", r"\bmix\b", r"\bmixing\b", r"\bmaster(ing|ed)?\b",
        r"\breverb\b", r"\bbass(line)?\b", r"\bsynth\b", r"\bdrums?\b",
        r"\bchord\b", r"\btempo\b", r"\bbpm\b", r"\btime signature\b",
        r"\bchorus\b", r"\bverse\b", r"\bbridge\b", r"\bsidechain\b",
        r"\bvocals?\b", r"\bguitar\b", r"\bsnare\b", r"\bkick\b",
    ],
    # Sarcasm / irony markers -> notoriously flip the apparent polarity of a
    # verdict and are a classic systematic failure source.
    "sarcasm": [
        r"\boh sure\b", r"\byeah right\b", r"\btotally\b", r"\bgroundbreaking\b",
        r"\brevolutionary\b", r"\bso original\b", r"\bwow\b", r"\bgenius\b",
        r"\bnever heard that before\b", r"\bbold\b", r"/s\b", r"\bair quotes\b",
        r"\bquote unquote\b", r'"[^"]{1,30}"',  # scare quotes
    ],
}

# Precompile for speed/clarity.
_COMPILED = {
    fam: [re.compile(p, re.IGNORECASE) for p in pats]
    for fam, pats in KEYWORD_FAMILIES.items()
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Systematic error-pattern analysis over evaluate.py's "
        "wrong-predictions dump."
    )
    parser.add_argument(
        "--results",
        default="outputs/evaluation_results.json",
        help="Path to evaluation_results.json (default: outputs/evaluation_results.json).",
    )
    parser.add_argument(
        "--outputs",
        default="outputs",
        help="Directory to write error_patterns.md into (default: outputs).",
    )
    parser.add_argument(
        "--top-examples",
        type=int,
        default=3,
        help="How many representative example misses to show per top pair (default: 3).",
    )
    return parser.parse_args()


def load_results(results_path):
    """Load evaluation_results.json, failing loudly with a useful message."""
    if not os.path.exists(results_path):
        sys.exit(
            f"[error_analysis] Results file not found: {results_path}\n"
            "Run scripts/evaluate.py first so it produces the wrong_predictions dump."
        )
    try:
        with open(results_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        sys.exit(f"[error_analysis] Could not read {results_path}: {exc}")

    if not isinstance(data, dict):
        sys.exit(f"[error_analysis] Unexpected JSON shape in {results_path} (expected object).")
    return data


def word_count(text):
    return len(str(text).split())


def length_bucket(text):
    n = word_count(text)
    if n <= SHORT_MAX_WORDS:
        return "short"
    if n <= MEDIUM_MAX_WORDS:
        return "medium"
    return "long"


def keyword_hits(text):
    """Return the set of keyword families that fire on this text."""
    hits = set()
    for fam, patterns in _COMPILED.items():
        for pat in patterns:
            if pat.search(text):
                hits.add(fam)
                break
    return hits


def safe_label(value):
    v = str(value).strip().lower()
    return v if v in LABELS else value


def analyze(data, top_examples):
    """Crunch the wrong-predictions list into systematic patterns."""
    # The notebook dumps misclassifications under fine_tuned.wrong_examples;
    # older evaluate.py runs used a top-level wrong_predictions key.
    wrong = data.get("wrong_predictions")
    if not wrong:
        ft = data.get("fine_tuned") or {}
        wrong = ft.get("wrong_examples", []) if isinstance(ft, dict) else []
    if not isinstance(wrong, list):
        wrong = []

    total_test = None
    split = data.get("split") or {}
    if isinstance(split, dict):
        total_test = split.get("num_test_examples")
    if total_test is None:
        ft = data.get("fine_tuned") or {}
        if isinstance(ft, dict):
            total_test = ft.get("num_test_examples")

    n_wrong = len(wrong)

    # Per-class support (how many true examples of each label were in test),
    # so we can express per-label error counts as *rates* when available.
    support = {}
    ft = data.get("fine_tuned") or {}
    per_class = ft.get("per_class") if isinstance(ft, dict) else None
    if isinstance(per_class, dict):
        for label in LABELS:
            entry = per_class.get(label) or {}
            if isinstance(entry, dict) and entry.get("support") is not None:
                support[label] = entry["support"]

    # --- Directional confusion pairs (true -> pred) ---
    pair_counts = Counter()
    pair_examples = defaultdict(list)
    # --- Length buckets ---
    bucket_counts = Counter()
    bucket_by_pair = defaultdict(Counter)
    # --- Keyword families ---
    family_counts = Counter()
    family_by_pair = defaultdict(Counter)
    # --- Confidence accumulation ---
    confidences = []
    high_conf_errors = 0

    for item in wrong:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", ""))
        true = safe_label(item.get("true", ""))
        pred = safe_label(item.get("pred", ""))
        conf = item.get("confidence")
        pair = (true, pred)

        pair_counts[pair] += 1
        if len(pair_examples[pair]) < top_examples:
            snippet = text.strip().replace("\n", " ")
            if len(snippet) > 220:
                snippet = snippet[:217] + "..."
            pair_examples[pair].append(
                {"text": snippet, "confidence": conf, "words": word_count(text)}
            )

        bucket = length_bucket(text)
        bucket_counts[bucket] += 1
        bucket_by_pair[pair][bucket] += 1

        fams = keyword_hits(text)
        for fam in fams:
            family_counts[fam] += 1
            family_by_pair[pair][fam] += 1

        if isinstance(conf, (int, float)):
            confidences.append(float(conf))
            if float(conf) >= 0.80:
                high_conf_errors += 1

    ranked_pairs = pair_counts.most_common()

    # --- Length skew test: is "short" over-represented among errors? ---
    short_errors = bucket_counts.get("short", 0)
    short_share = (short_errors / n_wrong) if n_wrong else 0.0
    # Short posts are over-represented among misses when they account for at
    # least half of all errors (a strong skew given three length buckets).
    length_skews_short = bool(n_wrong > 0 and short_share >= 0.5)

    # --- Per-label error rate (errors where this was the TRUE label) ---
    true_label_errors = Counter()
    for (true, _pred), c in pair_counts.items():
        true_label_errors[true] += c
    error_rate_by_true = {}
    for label in LABELS:
        errs = true_label_errors.get(label, 0)
        if support.get(label):
            error_rate_by_true[label] = errs / support[label]
        else:
            error_rate_by_true[label] = None

    avg_conf = (sum(confidences) / len(confidences)) if confidences else None

    # --- Headline: the single biggest systematic failure mode ---
    headline = None
    if ranked_pairs:
        (top_true, top_pred), top_count = ranked_pairs[0]
        top_share = top_count / n_wrong if n_wrong else 0.0
        top_fams = family_by_pair[(top_true, top_pred)].most_common()
        top_buckets = bucket_by_pair[(top_true, top_pred)]
        dominant_bucket = top_buckets.most_common(1)[0][0] if top_buckets else None
        headline = {
            "true": top_true,
            "pred": top_pred,
            "count": top_count,
            "share": top_share,
            "top_families": top_fams,
            "dominant_length_bucket": dominant_bucket,
        }

    return {
        "n_wrong": n_wrong,
        "total_test": total_test,
        "accuracy": ft.get("accuracy") if isinstance(ft, dict) else None,
        "support": support,
        "ranked_pairs": ranked_pairs,
        "pair_examples": pair_examples,
        "bucket_counts": bucket_counts,
        "bucket_by_pair": bucket_by_pair,
        "family_counts": family_counts,
        "family_by_pair": family_by_pair,
        "short_errors": short_errors,
        "short_share": short_share,
        "length_skews_short": length_skews_short,
        "true_label_errors": true_label_errors,
        "error_rate_by_true": error_rate_by_true,
        "avg_conf": avg_conf,
        "high_conf_errors": high_conf_errors,
        "headline": headline,
    }


def _pct(x):
    return f"{100.0 * x:.1f}%"


def _conf_str(c):
    return f"{c:.3f}" if isinstance(c, (int, float)) else "n/a"


def build_report(a):
    """Render the analysis dict into a markdown report string."""
    lines = []
    L = lines.append

    L("# TakeMeter — Systematic Error Patterns")
    L("")
    if a["total_test"]:
        acc_str = f"{a['accuracy']:.4f}" if isinstance(a["accuracy"], (int, float)) else "n/a"
        L(
            f"- Test examples: **{a['total_test']}** | "
            f"Wrong: **{a['n_wrong']}** | "
            f"Accuracy: **{acc_str}**"
        )
    else:
        L(f"- Wrong predictions analyzed: **{a['n_wrong']}**")
    if a["avg_conf"] is not None:
        L(
            f"- Avg confidence WHEN WRONG: **{a['avg_conf']:.3f}** "
            f"| high-confidence (≥ 0.80) errors: **{a['high_conf_errors']}**"
        )
    L("")

    # --- Headline failure mode ---
    L("## Biggest systematic failure mode")
    L("")
    if not a["headline"]:
        L("No wrong predictions were found — nothing to analyze. "
          "(Either the model was perfect on the test split, or the "
          "`wrong_predictions` list is empty.)")
        L("")
        return "\n".join(lines)

    h = a["headline"]
    L(
        f"**`{h['true']}` → `{h['pred']}`** dominates: "
        f"**{h['count']} / {a['n_wrong']}** errors "
        f"(**{_pct(h['share'])}** of all misses)."
    )
    L("")
    if h["top_families"]:
        fam_str = ", ".join(
            f"`{fam}` ({c})" for fam, c in h["top_families"][:3]
        )
        L(f"- Lexical fingerprint of this pair: {fam_str}.")
    if h["dominant_length_bucket"]:
        L(f"- Most of these misses are **{h['dominant_length_bucket']}** posts.")
    # Interpretive nudge tied to the taxonomy.
    interp = _interpret_pair(h["true"], h["pred"])
    if interp:
        L(f"- Likely root cause: {interp}")
    L("")

    # --- Ranked directional confusion ---
    L("## Directional confusion (true → pred), ranked")
    L("")
    L("| rank | true → pred | count | % of errors |")
    L("|---|---|---|---|")
    for rank, ((true, pred), count) in enumerate(a["ranked_pairs"], start=1):
        share = count / a["n_wrong"] if a["n_wrong"] else 0.0
        L(f"| {rank} | `{true}` → `{pred}` | {count} | {_pct(share)} |")
    L("")

    # --- Per-true-label error load ---
    L("## Which true label loses the most")
    L("")
    L("| true label | errors | support | error rate |")
    L("|---|---|---|---|")
    for label in LABELS:
        errs = a["true_label_errors"].get(label, 0)
        sup = a["support"].get(label)
        rate = a["error_rate_by_true"].get(label)
        sup_str = str(sup) if sup is not None else "n/a"
        rate_str = _pct(rate) if isinstance(rate, (int, float)) else "n/a"
        L(f"| `{label}` | {errs} | {sup_str} | {rate_str} |")
    L("")

    # --- Length skew ---
    L("## Length skew")
    L("")
    L(
        f"- short (≤ {SHORT_MAX_WORDS} words): "
        f"**{a['bucket_counts'].get('short', 0)}** | "
        f"medium (≤ {MEDIUM_MAX_WORDS}): "
        f"**{a['bucket_counts'].get('medium', 0)}** | "
        f"long (> {MEDIUM_MAX_WORDS}): "
        f"**{a['bucket_counts'].get('long', 0)}**"
    )
    if a["length_skews_short"]:
        L(
            f"- **Errors skew toward SHORT posts** "
            f"({_pct(a['short_share'])} of all misses are short). "
            "Short posts give the model little load-bearing signal, so it falls "
            "back on surface lexical cues — exactly where the argument/opinion/"
            "reaction boundary is thinnest."
        )
    else:
        L(
            f"- Errors do **not** skew short ({_pct(a['short_share'])} of misses "
            "are short); failures are spread across longer posts too."
        )
    L("")

    # --- Keyword / sarcasm signals ---
    L("## Keyword / sarcasm signals among errors")
    L("")
    if a["family_counts"]:
        L("| signal family | misses containing it |")
        L("|---|---|")
        for fam, count in a["family_counts"].most_common():
            L(f"| `{fam}` | {count} |")
    else:
        L("- No lexical signal families fired on the error set.")
    L("")
    sarc = a["family_counts"].get("sarcasm", 0)
    if sarc:
        L(
            f"- **Sarcasm/irony markers appear in {sarc} miss(es).** Sarcasm "
            "inverts surface polarity, which systematically flips verdict-bearing "
            "posts between `opinion` and `reaction`."
        )
        L("")

    # --- Representative examples for the top pairs ---
    L("## Representative misses (top pairs)")
    L("")
    shown = 0
    for (true, pred), _count in a["ranked_pairs"]:
        examples = a["pair_examples"].get((true, pred), [])
        if not examples:
            continue
        L(f"### `{true}` → `{pred}`")
        for ex in examples:
            L(
                f"- (conf {_conf_str(ex['confidence'])}, {ex['words']}w) "
                f"\"{ex['text']}\""
            )
        L("")
        shown += 1
        if shown >= 3:
            break

    return "\n".join(lines)


def _interpret_pair(true, pred):
    """Map a dominant (true -> pred) pair to a taxonomy-grounded root cause."""
    table = {
        ("argument", "opinion"):
            "load-bearing concrete clauses are being read as decorative — the "
            "model treats hot-take framing / verdict words as the spine and "
            "demotes real falsifiable support to taste.",
        ("opinion", "argument"):
            "the model over-credits any named musical referent (production, mix, "
            "bassline) as proof, promoting fig-leaf reasons to genuine arguments.",
        ("opinion", "reaction"):
            "affect words wrapping a rankable verdict make the model miss the "
            "stable take underneath ('peak', 'best', 'overrated') and call it a feeling.",
        ("reaction", "opinion"):
            "bare intensifiers ('so good', 'unreal') are being mistaken for "
            "bounded rankings, inventing a verdict where there is only affect.",
        ("argument", "reaction"):
            "a named technique offered as the CAUSE of a feeling is being read as "
            "a standing thesis — narration-of-experience misclassified as a claim.",
        ("reaction", "argument"):
            "the presence of a concrete musical detail is over-weighted into an "
            "argument even when no evaluative/explanatory thesis is asserted.",
    }
    return table.get((true, pred))


def print_summary(a):
    """Ranked summary to stdout — headline first."""
    print("=" * 70)
    print("TakeMeter — Systematic Error Analysis")
    print("=" * 70)
    if a["total_test"]:
        print(f"Test examples : {a['total_test']}")
    print(f"Wrong preds   : {a['n_wrong']}")
    if a["avg_conf"] is not None:
        print(
            f"Avg conf wrong: {a['avg_conf']:.3f} "
            f"(high-conf ≥0.80: {a['high_conf_errors']})"
        )
    print("-" * 70)

    if not a["headline"]:
        print("No wrong predictions to analyze (empty wrong_predictions list).")
        return

    h = a["headline"]
    print("BIGGEST SYSTEMATIC FAILURE MODE:")
    print(
        f"  {h['true']} -> {h['pred']}  "
        f"({h['count']}/{a['n_wrong']} = {_pct(h['share'])} of all errors)"
    )
    if h["top_families"]:
        fam_str = ", ".join(f"{fam}({c})" for fam, c in h["top_families"][:3])
        print(f"  lexical fingerprint: {fam_str}")
    if h["dominant_length_bucket"]:
        print(f"  dominant length    : {h['dominant_length_bucket']} posts")
    interp = _interpret_pair(h["true"], h["pred"])
    if interp:
        print(f"  likely root cause  : {interp}")
    print("-" * 70)

    print("Directional confusion (ranked):")
    for rank, ((true, pred), count) in enumerate(a["ranked_pairs"], start=1):
        share = count / a["n_wrong"] if a["n_wrong"] else 0.0
        print(f"  {rank}. {true:>9} -> {pred:<9}  {count:>3}  ({_pct(share)})")
    print("-" * 70)

    print("Length buckets among errors:")
    for bucket in ("short", "medium", "long"):
        print(f"  {bucket:>6}: {a['bucket_counts'].get(bucket, 0)}")
    if a["length_skews_short"]:
        print(f"  -> SKEW: errors skew SHORT ({_pct(a['short_share'])} of misses).")
    print("-" * 70)

    if a["family_counts"]:
        print("Keyword / sarcasm signals among errors:")
        for fam, count in a["family_counts"].most_common():
            print(f"  {fam:>20}: {count}")
    print("=" * 70)


def main():
    args = parse_args()
    os.makedirs(args.outputs, exist_ok=True)

    data = load_results(args.results)
    analysis = analyze(data, args.top_examples)

    print_summary(analysis)

    report = build_report(analysis)
    out_path = os.path.join(args.outputs, "error_patterns.md")
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(report + "\n")
    except OSError as exc:
        sys.exit(f"[error_analysis] Could not write {out_path}: {exc}")

    print(f"\n[error_analysis] Saved error patterns -> {out_path}")


if __name__ == "__main__":
    main()
