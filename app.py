"""
app.py

Gradio interface for TakeMeter — a music-discourse-quality classifier that
sorts a r/LetsTalkMusic / r/indieheads post into one of three labels:

    argument · opinion · reaction

It loads the fine-tuned DistilBERT model from ./model/ (downloaded from the
training Colab / produced by train.py) and shows the predicted label plus the
confidence score for all three classes.

Run with:
    python app.py

Then open the localhost URL shown in your terminal (usually
http://localhost:7860, but check your terminal — the port may differ).

Design notes:
- Heavy ML imports (torch / transformers) are kept LAZY and guarded so this
  module stays importable for a smoke check even when those libraries or the
  model directory are missing.
- If ./model/ is absent the app STILL launches and shows a clear, friendly
  message telling the user to run training (train.py / the Colab notebook)
  first — it never crashes on import or on launch.
"""

import os

import gradio as gr

# ── configuration ─────────────────────────────────────────────────────────────

# Label order matters: it must match the label2id used during fine-tuning.
LABELS = ["argument", "opinion", "reaction"]

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

# Lazily-initialised, process-wide cache for the loaded pipeline + any load error.
_CLASSIFIER = None
_LOAD_ERROR = None

NO_MODEL_MESSAGE = (
    "⚠️ **No fine-tuned model found.**\n\n"
    f"I looked for a saved model in `{MODEL_DIR}` but didn't find one, so I "
    "can't classify posts yet.\n\n"
    "To get the classifier running:\n"
    "1. Fine-tune `distilbert-base-uncased` on `data/takemeter_dataset.csv` "
    "using the training Colab notebook (or `train.py`).\n"
    "2. Download / save the trained model files (`config.json`, "
    "`model.safetensors` or `pytorch_model.bin`, and the tokenizer files) into "
    f"a folder named `model/` next to `app.py`.\n"
    "3. Re-run `python app.py`.\n\n"
    "The interface itself is working — it just needs a trained model to point at."
)

EXAMPLE_POSTS = [
    # argument — load-bearing, falsifiable musical support
    "Hot take but Radiohead's 'Kid A' aged better than 'OK Computer' specifically "
    "because of the production. OKC still leans on conventional rock dynamics — "
    "verse, chorus, big guitar payoff. Kid A buries the guitars, runs Thom's "
    "vocals through the ondes Martenot and heavy filtering, and lets the rhythm "
    "section drive. That structural choice is why it doesn't sound dated 25 years "
    "later the way late-90s alt-rock production does.",
    # opinion — confident verdict, no checkable support
    "Honestly Tame Impala peaked with Lonerism and everything after is overrated. "
    "Currents is fine I guess but it's nowhere near as good. Fight me.",
    # reaction — pure terminal affect, no verdict
    "JUST got back from the Wednesday show and I am SHAKING. When they closed with "
    "'Bull Believer' the whole room lost it, I have never screamed like that in my "
    "life. No thoughts left, just static.",
    # opinion — fig-leaf reasons that are restated opinions
    "Mac DeMarco is overrated, his songs all sound the same and the production is lazy.",
]


# ── model loading (lazy + guarded) ─────────────────────────────────────────────

def _load_classifier():
    """Load and cache the fine-tuned text-classification pipeline.

    Returns the pipeline on success, or None on failure (with the reason stored
    in the module-level ``_LOAD_ERROR``). All heavy imports happen here so the
    module remains importable without torch/transformers installed.
    """
    global _CLASSIFIER, _LOAD_ERROR

    if _CLASSIFIER is not None:
        return _CLASSIFIER
    if _LOAD_ERROR is not None:
        # We already tried and failed — don't keep retrying on every request.
        return None

    if not os.path.isdir(MODEL_DIR):
        _LOAD_ERROR = NO_MODEL_MESSAGE
        return None

    try:
        # Heavy imports are intentionally deferred to call time.
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            TextClassificationPipeline,
        )

        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        # return_all_scores -> one score per class, so we can show all three.
        _CLASSIFIER = TextClassificationPipeline(
            model=model,
            tokenizer=tokenizer,
            return_all_scores=True,
            truncation=True,
        )
        return _CLASSIFIER
    except Exception as exc:  # noqa: BLE001 — surface any load failure friendly-ly
        _LOAD_ERROR = (
            "⚠️ **Couldn't load the model.**\n\n"
            f"A `model/` folder exists at `{MODEL_DIR}`, but loading it failed "
            f"with:\n\n```\n{exc}\n```\n\n"
            "Check that `transformers` and `torch` are installed and that the "
            "folder contains a complete fine-tuned model + tokenizer."
        )
        return None


def _id_to_label(raw_label: str, index: int) -> str:
    """Map a pipeline label (e.g. 'LABEL_0' or a real name) to our class name."""
    if raw_label in LABELS:
        return raw_label
    if raw_label.upper().startswith("LABEL_"):
        try:
            return LABELS[int(raw_label.split("_")[-1])]
        except (ValueError, IndexError):
            pass
    # Fall back to positional ordering.
    return LABELS[index] if index < len(LABELS) else raw_label


# ── prediction handler ─────────────────────────────────────────────────────────

def classify_post(post: str):
    """Classify one post.

    Returns a tuple of:
        (gr.Label-compatible dict of {label: confidence}, status_markdown)
    """
    if not post or not post.strip():
        return {}, "Paste a music-discussion post above, then hit **Classify**. 🎧"

    clf = _load_classifier()
    if clf is None:
        # _LOAD_ERROR is always set when clf is None.
        return {}, _LOAD_ERROR or NO_MODEL_MESSAGE

    try:
        raw = clf(post.strip())
    except Exception as exc:  # noqa: BLE001
        return {}, f"⚠️ Something went wrong during classification:\n\n```\n{exc}\n```"

    # TextClassificationPipeline(return_all_scores=True) yields [[{label,score}, ...]].
    scores = raw[0] if raw and isinstance(raw[0], list) else raw

    confidences = {}
    for i, entry in enumerate(scores):
        label = _id_to_label(str(entry["label"]), i)
        confidences[label] = float(entry["score"])

    top = max(confidences, key=confidences.get)
    status = (
        f"**Prediction: `{top}`** — {confidences[top] * 100:.1f}% confident.\n\n"
        "Full confidence breakdown is shown on the right."
    )
    return confidences, status


# ── interface ──────────────────────────────────────────────────────────────────

def build_interface():
    with gr.Blocks(title="TakeMeter") as demo:
        gr.Markdown(
            """
# TakeMeter 🎚️
A discourse-quality classifier for music talk (r/LetsTalkMusic · r/indieheads).
Paste a post about an album, show, or song and TakeMeter sorts it into one of three kinds of take:

- **argument** — a verdict backed by a specific, checkable musical reason
- **opinion** — a confident value judgment with no load-bearing support
- **reaction** — an in-the-moment emotional response, no rankable verdict
            """
        )

        with gr.Row():
            post_input = gr.Textbox(
                label="Music-discussion post",
                placeholder=(
                    "e.g. Kid A aged better than OK Computer because the "
                    "production buries the guitars and lets the rhythm section drive…"
                ),
                lines=8,
                scale=3,
            )
            with gr.Column(scale=2):
                label_output = gr.Label(
                    label="Confidence by class",
                    num_top_classes=3,
                )

        with gr.Row():
            submit_btn = gr.Button("Classify", variant="primary")

        status_output = gr.Markdown("")

        gr.Examples(
            examples=[[p] for p in EXAMPLE_POSTS],
            inputs=[post_input],
            label="Try these posts",
        )

        outputs = [label_output, status_output]
        submit_btn.click(classify_post, [post_input], outputs)
        post_input.submit(classify_post, [post_input], outputs)

    return demo


if __name__ == "__main__":
    demo = build_interface()
    demo.launch()
