"""TakeMeter zero-shot baseline classifier (Groq llama-3.3-70b-versatile).

Classifies a music-talk post into one of three mutually exclusive labels:
argument, opinion, reaction.

House conventions:
- groq==0.15.0, model "llama-3.3-70b-versatile"
- GROQ_API_KEY loaded via python-dotenv; validated non-empty and not "your_key_here"
- Groq calls wrapped in try/except
- .env is never committed

The `groq` package is imported lazily (inside the client builder) so that this
module can be imported for prompt-building / parsing without groq installed.

Usage:
    python baseline_groq.py "Radiohead's Kid A aged better than OK Computer because ..."
"""

from __future__ import annotations

import os
import re
import sys
from typing import List, Optional

# Locked label set. Order matters for label2id parity with the rest of the
# pipeline: argument=0, opinion=1, reaction=2.
LABELS: List[str] = ["argument", "opinion", "reaction"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

MODEL = "llama-3.3-70b-versatile"


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #
def build_prompt(text: str) -> str:
    """Build the zero-shot classification prompt for a single post.

    Embeds the label definitions and instructs the model to output ONLY one
    label name. Returns the full user-message string.
    """
    return f"""You are an expert annotator for "TakeMeter", a classifier of \
music-discourse quality on r/LetsTalkMusic and r/indieheads. Classify the \
post below into EXACTLY ONE of three mutually exclusive labels.

LABELS AND DEFINITIONS:

argument:
  A claim about music backed by a load-bearing, specific, checkable reason — a
  named musical element (production, structure, instrumentation, lyrics, mix),
  an identifiable comparison, or real evidence (dates, charts, influence
  chains) — such that the verdict would be meaningfully undermined if that
  concrete clause turned out to be false. The specific clause must do the work
  of the verdict; a trivial concrete detail bolted onto a taste ranking does
  NOT count. Blanket universals ("all his songs sound the same") and aesthetic
  conclusions the facts merely decorate are NOT argument.

opinion:
  A confident value judgment or preference about music — a verdict like
  "overrated", "their best", "mid", "better than X", "peaked", "masterpiece",
  or a bounded superlative ("best ever", "saddest of all time") — asserted
  WITHOUT load-bearing, falsifiable support. Includes verdicts propped up only
  by vague restatements ("repetitive", "lazy", "soulless") or by checkable
  facts that cannot entail the aesthetic conclusion. Tie-breaker: if a fan who
  disagrees could only say "no it isn't", it's opinion.

reaction:
  An immediate emotional response to a specific song, album, show, or piece of
  music news — a feeling reported in the moment ("gave me chills", "on repeat
  all day", "screaming", "obsessed") with essentially NO rankable verdict
  attached, even if a concrete musical detail is named as the CAUSE of the
  feeling. Bare intensifiers ("so good", "unreal") with no comparison class
  stay reaction. If removing the feeling leaves almost nothing and no verdict
  anyone could dispute on the merits, it's reaction.

DECISION ORDER:
  1. Is there a stable, rankable verdict about the music (best/worst/overrated/
     better-than/masterpiece/peak/X-out-of-10)? If no verdict and it's mostly
     felt-in-the-moment affect -> reaction.
  2. If there IS a verdict: is it supported by a specific, falsifiable musical
     fact at a locatable instance that the verdict actually stands on, AND is
     the verdict debatable on those facts? If yes -> argument. Otherwise ->
     opinion.

POST:
\"\"\"{text}\"\"\"

Respond with ONLY one word — exactly one of: argument, opinion, reaction.
Do not explain. Do not add punctuation. Output only the single label."""


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_label(response: Optional[str]) -> Optional[str]:
    """Map a raw model response to one of LABELS, or None if unparseable.

    Robust to: surrounding whitespace, quotes/punctuation, wrong case, and the
    model wrapping the label inside a sentence. If multiple distinct labels
    appear, returns None (ambiguous). Returns None for empty/None input.
    """
    if not response:
        return None

    lowered = response.lower()
    # Find every label token as a whole word.
    found = []
    for label in LABELS:
        if re.search(r"\b" + re.escape(label) + r"\b", lowered):
            found.append(label)

    if len(found) == 1:
        return found[0]

    if len(found) > 1:
        # Ambiguous if genuinely different labels were mentioned.
        if len(set(found)) > 1:
            return None
        return found[0]

    # Fallback: strip quotes/punctuation/whitespace and exact-match a bare token.
    token = response.strip().strip("\"'`.,!?:;()[]{}").strip().lower()
    if token in LABEL2ID:
        return token

    return None


# --------------------------------------------------------------------------- #
# Groq client
# --------------------------------------------------------------------------- #
def _load_api_key() -> str:
    """Load and validate GROQ_API_KEY from the environment / .env file."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        # python-dotenv optional at runtime if the var is already exported.
        pass

    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "your_key_here":
        raise RuntimeError(
            "GROQ_API_KEY is missing or a placeholder. Set it in a .env file "
            "(never commit .env) or export it in your environment."
        )
    return key


def _build_client():
    """Construct a Groq client from a validated API key (lazy import)."""
    key = _load_api_key()
    from groq import Groq  # imported lazily so tests need not install groq

    return Groq(api_key=key)


def _call_groq(client, prompt: str) -> Optional[str]:
    """Single chat completion call, returning raw content or None on failure."""
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=16,
        )
        return resp.choices[0].message.content
    except Exception as exc:  # noqa: BLE001 - house convention: wrap Groq calls
        print(f"[baseline_groq] Groq call failed: {exc}", file=sys.stderr)
        return None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def classify(text: str, client=None) -> Optional[str]:
    """Classify a single post. Returns a label or None if unparseable/failed."""
    if client is None:
        client = _build_client()
    raw = _call_groq(client, build_prompt(text))
    return parse_label(raw)


def classify_batch(texts: List[str], client=None) -> List[Optional[str]]:
    """Classify many posts, reusing one client. Returns a label-or-None list."""
    if client is None:
        client = _build_client()
    return [classify(text, client=client) for text in texts]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python baseline_groq.py "<post text>"', file=sys.stderr)
        sys.exit(1)

    post = " ".join(sys.argv[1:])
    try:
        label = classify(post)
    except RuntimeError as exc:
        print(f"[baseline_groq] {exc}", file=sys.stderr)
        sys.exit(1)
    if label is None:
        print("UNPARSEABLE", file=sys.stderr)
        sys.exit(2)
    print(label)
