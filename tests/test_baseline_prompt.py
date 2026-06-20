"""Tests for the TakeMeter zero-shot baseline (scripts/baseline_groq.py).

These tests run with only pytest + stdlib installed. The Groq client is mocked
(no network, no real GROQ_API_KEY required); `groq` and `torch` are never
imported.
"""

import os
import sys
from unittest import mock

import pytest

# Make scripts/ importable regardless of where pytest is invoked from.
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import baseline_groq as bg  # noqa: E402


# --------------------------------------------------------------------------- #
# build_prompt
# --------------------------------------------------------------------------- #
def test_build_prompt_contains_all_label_names():
    prompt = bg.build_prompt("Some post about a Radiohead album.")
    for label in ("argument", "opinion", "reaction"):
        assert label in prompt, f"label {label!r} missing from prompt"


def test_build_prompt_embeds_the_post_text():
    text = "UNIQUE_MARKER_TEXT_12345"
    assert text in bg.build_prompt(text)


def test_build_prompt_instructs_single_label_output():
    prompt = bg.build_prompt("anything").lower()
    # Must steer the model toward emitting only one label name.
    assert "only" in prompt


# --------------------------------------------------------------------------- #
# parse_label
# --------------------------------------------------------------------------- #
def test_parse_label_clean_output():
    assert bg.parse_label("argument") == "argument"
    assert bg.parse_label("opinion") == "opinion"
    assert bg.parse_label("reaction") == "reaction"


def test_parse_label_wrapped_in_sentence():
    resp = "Based on the taxonomy, this post is best labeled as opinion."
    assert bg.parse_label(resp) == "opinion"


def test_parse_label_wrong_case_and_punctuation():
    assert bg.parse_label("ARGUMENT") == "argument"
    assert bg.parse_label('"Reaction".') == "reaction"
    assert bg.parse_label("  Opinion\n") == "opinion"


def test_parse_label_unparseable_returns_none():
    assert bg.parse_label("I have no idea what this is") is None
    assert bg.parse_label("") is None
    assert bg.parse_label(None) is None


def test_parse_label_ambiguous_multiple_labels_returns_none():
    # Two distinct labels mentioned -> ambiguous -> None.
    assert bg.parse_label("this could be argument or opinion") is None


# --------------------------------------------------------------------------- #
# classify (with a MOCKED Groq client — no network, no real key)
# --------------------------------------------------------------------------- #
def _make_mock_client(content):
    """Build a fake client mimicking client.chat.completions.create(...)."""
    message = mock.Mock()
    message.content = content
    choice = mock.Mock()
    choice.message = message
    completion = mock.Mock()
    completion.choices = [choice]

    client = mock.Mock()
    client.chat.completions.create.return_value = completion
    return client


def test_classify_with_injected_mock_client():
    client = _make_mock_client("opinion")
    assert bg.classify("Tame Impala peaked with Lonerism, fight me.", client=client) == "opinion"
    client.chat.completions.create.assert_called_once()


def test_classify_wrapped_sentence_response():
    client = _make_mock_client("The correct label here is reaction!")
    assert bg.classify("JUST got back from the show and I am SHAKING", client=client) == "reaction"


def test_classify_handles_groq_exception_returns_none():
    client = mock.Mock()
    client.chat.completions.create.side_effect = RuntimeError("boom")
    assert bg.classify("whatever", client=client) is None


def test_classify_batch_reuses_client():
    client = _make_mock_client("argument")
    out = bg.classify_batch(["a", "b", "c"], client=client)
    assert out == ["argument", "argument", "argument"]
    assert client.chat.completions.create.call_count == 3


# --------------------------------------------------------------------------- #
# API key validation (no real key needed)
# --------------------------------------------------------------------------- #
def test_load_api_key_rejects_placeholder():
    with mock.patch.dict(os.environ, {"GROQ_API_KEY": "your_key_here"}, clear=False):
        with pytest.raises(RuntimeError):
            bg._load_api_key()


def test_load_api_key_rejects_empty():
    with mock.patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
        with pytest.raises(RuntimeError):
            bg._load_api_key()
