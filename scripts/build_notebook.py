#!/usr/bin/env python3
"""Builds the TakeMeter.ipynb Colab notebook (nbformat v4)."""
import os
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

cells = []
def md(src): cells.append(new_markdown_cell(src))
def code(src): cells.append(new_code_cell(src))

# ----------------------------------------------------------------------------
# Title
# ----------------------------------------------------------------------------
md(
"""# TakeMeter — Music Discourse-Quality Classifier

Fine-tune **distilbert-base-uncased** to classify music-talk posts from
**r/LetsTalkMusic** + **r/indieheads** into three mutually exclusive labels:

| id | label    |
|----|----------|
| 0  | argument |
| 1  | opinion  |
| 2  | reaction |

This notebook runs **top-to-bottom on a Colab T4 GPU**. It:

1. Installs deps + imports.
2. Loads the labeled CSV (`text,label,notes,source`).
3. Splits 70/15/15 (stratified, `random_state=42`) and tokenizes.
4. Fine-tunes DistilBERT with the documented hyperparameters.
5. Evaluates on the **held-out TEST split** (accuracy + per-class P/R/F1 + confusion matrix).
6. Runs a **zero-shot Groq baseline** (`llama-3.3-70b-versatile`) on the same TEST split.
7. Produces a side-by-side comparison and writes `evaluation_results.json`.

> **Runtime:** set **Runtime ▸ Change runtime type ▸ T4 GPU** before running.
"""
)

# ----------------------------------------------------------------------------
# Section 0
# ----------------------------------------------------------------------------
md(
"""## Section 0 — Install dependencies & imports

Installs `transformers`, `datasets`, `scikit-learn`, `torch`, `groq`,
`pandas`, and `matplotlib`, then imports everything used downstream.
"""
)

code(
"""# --- Section 0: install dependencies ---------------------------------------
# Run once per Colab session. Torch ships with the T4 runtime; we still pin the
# rest so the notebook is reproducible.
!pip install -q "transformers>=4.40,<5" "datasets>=2.19" scikit-learn "groq==0.15.0" pandas matplotlib

print("Dependencies installed.")
"""
)

code(
'''# --- Section 0: imports -----------------------------------------------------
import os
import re
import json
import random
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

# Reproducibility -------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
set_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__} | device: {DEVICE}")
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no GPU detected. Set Runtime > Change runtime type > T4 GPU.")
'''
)

# ----------------------------------------------------------------------------
# Section 1
# ----------------------------------------------------------------------------
md(
"""## Section 1 — Labels & data upload

We define the canonical label maps (**order matters** — it fixes `label2id`)
and upload the single dataset CSV. The CSV has columns
`text,label,notes,source`; only `text` and `label` are used for modeling.
"""
)

code(
'''# --- Section 1: canonical label maps ----------------------------------------
# Order is locked: argument=0, opinion=1, reaction=2.
LABELS = ["argument", "opinion", "reaction"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

print("LABEL2ID:", LABEL2ID)
print("ID2LABEL:", ID2LABEL)
'''
)

code(
'''# --- Section 1: upload the dataset CSV --------------------------------------
# In Colab this opens a file picker. Choose data/takemeter_dataset.csv.
# If you re-run after an upload, we fall back to any CSV already on disk.
CSV_NAME = "takemeter_dataset.csv"

csv_path = None
try:
    from google.colab import files  # type: ignore
    uploaded = files.upload()
    if uploaded:
        csv_path = list(uploaded.keys())[0]
except ImportError:
    print("Not running in Colab — looking for the CSV on disk.")

if csv_path is None:
    for cand in (CSV_NAME, f"data/{CSV_NAME}", f"/content/{CSV_NAME}"):
        if os.path.exists(cand):
            csv_path = cand
            break

if csv_path is None or not os.path.exists(csv_path):
    raise FileNotFoundError(
        "Could not find the dataset CSV. Upload takemeter_dataset.csv when prompted."
    )

print("Using CSV:", csv_path)
'''
)

code(
'''# --- Section 1: load with pandas + sanity-check -----------------------------
df = pd.read_csv(csv_path)
print("Shape:", df.shape)
print("Columns:", list(df.columns))

assert "text" in df.columns and "label" in df.columns, \\
    "CSV must contain 'text' and 'label' columns."

# Normalize + drop empties.
df["text"] = df["text"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df = df[(df["text"] != "") & df["label"].isin(LABELS)].reset_index(drop=True)

bad = set(df["label"].unique()) - set(LABELS)
assert not bad, f"Unexpected labels found: {bad}"

df["label_id"] = df["label"].map(LABEL2ID)

print("\\nRows after cleaning:", len(df))
print("\\nLabel distribution:")
print(df["label"].value_counts())
df.head()
'''
)

# ----------------------------------------------------------------------------
# Section 2
# ----------------------------------------------------------------------------
md(
"""## Section 2 — Train / val / test split + tokenization

Stratified **70 / 15 / 15** split with `random_state=42`, then tokenize with the
`distilbert-base-uncased` tokenizer. We print split sizes and the per-split
label distribution so the stratification is auditable.
"""
)

code(
'''# --- Section 2: stratified 70/15/15 split -----------------------------------
# First carve out 15% test, then split the remaining 85% into train/val so that
# val is 15% of the WHOLE dataset (0.15 / 0.85 of the remainder).
train_val_df, test_df = train_test_split(
    df,
    test_size=0.15,
    random_state=SEED,
    stratify=df["label_id"],
)
val_fraction = 0.15 / 0.85
train_df, val_df = train_test_split(
    train_val_df,
    test_size=val_fraction,
    random_state=SEED,
    stratify=train_val_df["label_id"],
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

total = len(df)
print(f"Total: {total}")
for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
    print(f"  {name:5s}: {len(part):4d}  ({len(part)/total:.1%})")

print("\\nLabel distribution per split:")
dist = pd.DataFrame({
    "train": train_df["label"].value_counts(),
    "val":   val_df["label"].value_counts(),
    "test":  test_df["label"].value_counts(),
}).reindex(LABELS)
print(dist)
'''
)

code(
'''# --- Section 2: tokenize with distilbert-base-uncased -----------------------
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def to_hf_dataset(pdf):
    return Dataset.from_pandas(
        pdf[["text", "label_id"]].rename(columns={"label_id": "labels"}),
        preserve_index=False,
    )

train_ds = to_hf_dataset(train_df)
val_ds = to_hf_dataset(val_df)
test_ds = to_hf_dataset(test_df)

def tokenize_fn(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
val_ds = val_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
test_ds = test_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
print("Tokenized. Example feature keys:", list(train_ds.features.keys()))
'''
)

# ----------------------------------------------------------------------------
# Section 3
# ----------------------------------------------------------------------------
md(
"""## Section 3 — Fine-tune DistilBERT

We load `distilbert-base-uncased` with `num_labels=3` (wired to our locked
label maps) and fine-tune with the Hugging Face `Trainer`.

> **Documented hyperparameters** (the defaults this project reports):
> **3 epochs**, learning rate **2e-5**, train batch size **16**.
> These are recorded here so the run is reproducible.
"""
)

code(
'''# --- Section 3: load model wired to the locked label maps -------------------
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    id2label=ID2LABEL,
    label2id=LABEL2ID,
)
model.to(DEVICE)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_precision": p,
        "macro_recall": r,
        "macro_f1": f1,
    }

print("Model loaded with label map:", model.config.id2label)
'''
)

code(
'''# --- Section 3: fine-tune with documented hyperparameters -------------------
NUM_EPOCHS = 3          # documented
LEARNING_RATE = 2e-5    # documented
TRAIN_BATCH_SIZE = 16   # documented
EVAL_BATCH_SIZE = 32

OUTPUT_DIR = "takemeter_distilbert"

# Keep TrainingArguments compatible across transformers versions.
ta_kwargs = dict(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    weight_decay=0.01,
    logging_steps=10,
    seed=SEED,
    report_to="none",
)
try:
    training_args = TrainingArguments(
        eval_strategy="epoch", save_strategy="no", **ta_kwargs
    )
except TypeError:
    # Older transformers used evaluation_strategy.
    training_args = TrainingArguments(
        evaluation_strategy="epoch", save_strategy="no", **ta_kwargs
    )

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

train_result = trainer.train()
print("\\nTraining done.")
print("Validation metrics:", trainer.evaluate())
'''
)

# ----------------------------------------------------------------------------
# Section 4
# ----------------------------------------------------------------------------
md(
"""## Section 4 — Evaluate the fine-tuned model on TEST

We score the **held-out TEST split** only. Reports accuracy, the full
per-class precision / recall / F1 (`classification_report`), a confusion matrix
**saved to `confusion_matrix.png`**, and a collected list of wrong predictions.
"""
)

code(
'''# --- Section 4: predict on TEST ---------------------------------------------
test_pred_output = trainer.predict(test_ds)
ft_logits = test_pred_output.predictions
ft_preds = np.argmax(ft_logits, axis=-1)
y_true = np.array(test_df["label_id"])

ft_accuracy = accuracy_score(y_true, ft_preds)
print(f"Fine-tuned TEST accuracy: {ft_accuracy:.4f}\\n")

print("Per-class report (fine-tuned):")
print(classification_report(
    y_true, ft_preds, labels=list(range(len(LABELS))),
    target_names=LABELS, digits=4, zero_division=0,
))

# Structured per-class metrics for the JSON report.
def per_class_metrics(y_true, y_pred):
    rep = classification_report(
        y_true, y_pred, labels=list(range(len(LABELS))),
        target_names=LABELS, output_dict=True, zero_division=0,
    )
    return {lbl: {
        "precision": rep[lbl]["precision"],
        "recall": rep[lbl]["recall"],
        "f1": rep[lbl]["f1-score"],
        "support": rep[lbl]["support"],
    } for lbl in LABELS}

ft_per_class = per_class_metrics(y_true, ft_preds)
'''
)

code(
'''# --- Section 4: confusion matrix -> confusion_matrix.png --------------------
ft_cm = confusion_matrix(y_true, ft_preds, labels=list(range(len(LABELS))))

fig, ax = plt.subplots(figsize=(5.5, 5))
im = ax.imshow(ft_cm, cmap="Blues")
ax.set_xticks(range(len(LABELS)), labels=LABELS)
ax.set_yticks(range(len(LABELS)), labels=LABELS)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"Fine-tuned DistilBERT — TEST (acc={ft_accuracy:.3f})")
for i in range(len(LABELS)):
    for j in range(len(LABELS)):
        ax.text(j, i, str(ft_cm[i, j]), ha="center", va="center",
                color="white" if ft_cm[i, j] > ft_cm.max() / 2 else "black")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved confusion_matrix.png")
'''
)

code(
'''# --- Section 4: collect wrong predictions -----------------------------------
ft_wrong = []
for i in range(len(test_df)):
    if ft_preds[i] != y_true[i]:
        ft_wrong.append({
            "text": test_df.loc[i, "text"],
            "true": ID2LABEL[int(y_true[i])],
            "pred": ID2LABEL[int(ft_preds[i])],
        })

print(f"Fine-tuned model got {len(ft_wrong)} / {len(test_df)} TEST examples wrong.\\n")
for w in ft_wrong[:10]:
    print(f"[true={w['true']:8s} pred={w['pred']:8s}] {w['text'][:120]}...")
'''
)

# ----------------------------------------------------------------------------
# Section 5
# ----------------------------------------------------------------------------
md(
"""## Section 5 — Zero-shot Groq baseline

A zero-shot baseline using **`llama-3.3-70b-versatile`** via the Groq API on the
**same TEST split**. The prompt embeds the three label definitions and instructs
the model to output **only the label name**. Responses are parsed robustly and
any unparseable outputs are flagged.

> Add your key in Colab: **🔑 (Secrets) ▸ add `GROQ_API_KEY`** and enable
> notebook access. The key must be non-empty and not the literal placeholder.
"""
)

code(
'''# --- Section 5: read GROQ_API_KEY -------------------------------------------
GROQ_API_KEY = None
try:
    from google.colab import userdata  # type: ignore
    GROQ_API_KEY = userdata.get("GROQ_API_KEY")
except Exception:
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not GROQ_API_KEY or GROQ_API_KEY.strip() == "" or GROQ_API_KEY == "your_key_here":
    raise ValueError(
        "GROQ_API_KEY is missing or a placeholder. Add it via Colab Secrets "
        "(key icon, name it GROQ_API_KEY) or set the env var, then re-run."
    )
print("GROQ_API_KEY loaded.")
'''
)

code(
'''# --- Section 5: build the zero-shot prompt ----------------------------------
GROQ_MODEL = "llama-3.3-70b-versatile"

LABEL_DEFINITIONS = """\\
- argument: A claim about music backed by a load-bearing, specific, checkable reason \\
(a named musical element such as production/structure/instrumentation/lyrics/mix, an \\
identifiable comparison, or real evidence like dates/charts/influence chains) such that \\
the verdict would be undermined if that concrete clause were false.
- opinion: A confident value judgment or preference (overrated, their best, mid, better \\
than X) asserted WITHOUT load-bearing falsifiable support — propped up only by vague \\
restatements or by facts that cannot establish the aesthetic verdict.
- reaction: An immediate emotional response to a song/album/show/news (gave me chills, \\
on repeat all day) with essentially no rankable verdict attached, even if a concrete \\
musical detail is named as the CAUSE of the feeling."""

SYSTEM_PROMPT = (
    "You are a precise text classifier for music-discussion posts. "
    "You output exactly one label and nothing else."
)

def build_user_prompt(text):
    return f"""Classify the following music-discussion post into exactly ONE of these three labels:

{LABEL_DEFINITIONS}

Rules:
- Output ONLY the single label name: argument, opinion, or reaction.
- No explanation, no punctuation, no extra words.

Post:
\\"\\"\\"{text}\\"\\"\\"

Label:"""

print("Prompt builder ready. Example:\\n")
print(build_user_prompt(test_df.loc[0, "text"])[:600], "...")
'''
)

code(
'''# --- Section 5: robust label parser -----------------------------------------
def parse_label(raw):
    """Return a canonical label, or None if unparseable."""
    if raw is None:
        return None
    s = raw.strip().lower()
    # Exact / contained match in priority order.
    for lbl in LABELS:
        if s == lbl:
            return lbl
    found = [lbl for lbl in LABELS if re.search(rf"\\b{lbl}\\b", s)]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        # Multiple labels mentioned — take the first occurrence in the text.
        positions = {lbl: s.find(lbl) for lbl in found}
        return min(positions, key=positions.get)
    return None
'''
)

code(
'''# --- Section 5: run the Groq zero-shot baseline over TEST -------------------
from groq import Groq

client = Groq(api_key=GROQ_API_KEY)

groq_raw_responses = []
groq_pred_labels = []
unparseable = []

for i, text in enumerate(test_df["text"].tolist()):
    raw = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(text)},
                ],
                temperature=0.0,
                max_tokens=8,
            )
            raw = resp.choices[0].message.content
            break
        except Exception as e:
            wait = 2 * (attempt + 1)
            print(f"  [warn] request {i} attempt {attempt+1} failed: {e} -> retry in {wait}s")
            time.sleep(wait)

    groq_raw_responses.append(raw)
    label = parse_label(raw)
    if label is None:
        unparseable.append({"index": int(i), "text": text, "raw": raw})
        # Fallback so the example still scores (counts as a miss unless lucky).
        label = "opinion"
    groq_pred_labels.append(label)

    if (i + 1) % 10 == 0:
        print(f"  processed {i+1}/{len(test_df)}")

print(f"\\nDone. Unparseable responses: {len(unparseable)}")
for u in unparseable[:5]:
    print(f"  idx={u['index']} raw={u['raw']!r}")
'''
)

code(
'''# --- Section 5: score the Groq baseline -------------------------------------
groq_preds = np.array([LABEL2ID[l] for l in groq_pred_labels])
groq_accuracy = accuracy_score(y_true, groq_preds)
print(f"Groq zero-shot TEST accuracy: {groq_accuracy:.4f}\\n")

print("Per-class report (Groq zero-shot):")
print(classification_report(
    y_true, groq_preds, labels=list(range(len(LABELS))),
    target_names=LABELS, digits=4, zero_division=0,
))

groq_per_class = per_class_metrics(y_true, groq_preds)
groq_cm = confusion_matrix(y_true, groq_preds, labels=list(range(len(LABELS))))

groq_wrong = []
for i in range(len(test_df)):
    if groq_preds[i] != y_true[i]:
        groq_wrong.append({
            "text": test_df.loc[i, "text"],
            "true": ID2LABEL[int(y_true[i])],
            "pred": ID2LABEL[int(groq_preds[i])],
        })
print(f"Groq baseline got {len(groq_wrong)} / {len(test_df)} wrong.")
'''
)

# ----------------------------------------------------------------------------
# Section 6
# ----------------------------------------------------------------------------
md(
"""## Section 6 — Comparison & `evaluation_results.json`

Side-by-side **baseline (Groq zero-shot) vs fine-tuned DistilBERT** table, then
write `evaluation_results.json` containing both models' accuracy, per-class
metrics, confusion matrices, and a few wrong examples each.
"""
)

code(
'''# --- Section 6: side-by-side comparison table -------------------------------
rows = []
rows.append(["accuracy", f"{groq_accuracy:.4f}", f"{ft_accuracy:.4f}"])
for lbl in LABELS:
    rows.append([
        f"{lbl} F1",
        f"{groq_per_class[lbl]['f1']:.4f}",
        f"{ft_per_class[lbl]['f1']:.4f}",
    ])

compare_df = pd.DataFrame(
    rows, columns=["metric", "Groq zero-shot (baseline)", "DistilBERT (fine-tuned)"]
)
print(compare_df.to_string(index=False))
'''
)

code(
'''# --- Section 6: write evaluation_results.json -------------------------------
results = {
    "labels": LABELS,
    "label2id": LABEL2ID,
    "test_size": int(len(test_df)),
    "hyperparameters": {
        "model": MODEL_NAME,
        "num_train_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "seed": SEED,
    },
    "fine_tuned": {
        "accuracy": float(ft_accuracy),
        "per_class": ft_per_class,
        "confusion_matrix": ft_cm.tolist(),
        "wrong_examples": ft_wrong[:10],
    },
    "baseline_groq_zero_shot": {
        "model": GROQ_MODEL,
        "accuracy": float(groq_accuracy),
        "per_class": groq_per_class,
        "confusion_matrix": groq_cm.tolist(),
        "wrong_examples": groq_wrong[:10],
        "unparseable_count": len(unparseable),
    },
}

with open("evaluation_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("Wrote evaluation_results.json")
print(json.dumps({
    "fine_tuned_accuracy": results["fine_tuned"]["accuracy"],
    "baseline_accuracy": results["baseline_groq_zero_shot"]["accuracy"],
}, indent=2))
'''
)

code(
'''# --- Section 6: (optional) download artifacts -------------------------------
try:
    from google.colab import files  # type: ignore
    files.download("evaluation_results.json")
    files.download("confusion_matrix.png")
except Exception as e:
    print("Skipping download (not in Colab or no files):", e)
'''
)

# ----------------------------------------------------------------------------
# Assemble + write
# ----------------------------------------------------------------------------
nb = new_notebook(cells=cells)
nb.metadata = {
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
}

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TakeMeter.ipynb")
with open(OUT, "w") as f:
    nbf.write(nb, f)

# Verify it re-reads as nbformat v4.
reread = nbf.read(OUT, 4)
nbf.validate(reread)
print(f"Wrote {OUT}")
print(f"Cells: {len(reread.cells)}  | nbformat v{reread.nbformat}.{reread.nbformat_minor}")
