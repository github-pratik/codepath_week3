# Run TakeMeter on Colab — foolproof checklist

Follow these in order. Each step has one job. Total time: ~15–25 min (mostly training).

---

### 0. Open the notebook
- [ ] Go to [Google Colab](https://colab.research.google.com/).
- [ ] **File → Upload notebook** → upload `notebook/TakeMeter.ipynb` from this repo.

### 1. Turn on the GPU
- [ ] **Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save.**
- [ ] (Optional sanity check: the first cell prints the device; it should say `cuda`.)

### 2. Upload the dataset
- [ ] In the Colab file panel (left sidebar, folder icon), click **Upload**.
- [ ] Upload `data/takemeter_dataset.csv`.
- [ ] Confirm it lands at the path the notebook expects (the notebook prints the row count — it should read **240** rows).

### 3. Add your Groq key as a secret
- [ ] Left sidebar → **🔑 Secrets**.
- [ ] **Add new secret** → Name: `GROQ_API_KEY` → Value: your real key.
- [ ] Toggle **Notebook access ON** for this secret.
- [ ] The key must be non-empty and must NOT be the literal `your_key_here`.

### 4. Run Sections 0–6 in order
Run each section top to bottom (do not skip):
- [ ] **Section 0** — install deps + setup (loads `GROQ_API_KEY`, prints device).
- [ ] **Section 1** — load + validate `takemeter_dataset.csv`.
- [ ] **Section 2** — stratified 70/15/15 split (`random_state=42`).
- [ ] **Section 3** — fine-tune `distilbert-base-uncased` (3 epochs, lr 2e-5, batch 16).
- [ ] **Section 4** — Groq `llama-3.3-70b-versatile` zero-shot baseline over the same test split.
- [ ] **Section 5** — evaluate both models (accuracy, macro-F1, per-class table, confusion matrix).
- [ ] **Section 6** — write `evaluation_results.json` + render `confusion_matrix.png`.

> If a Groq call fails, the baseline cell catches it and reports the error — re-check the secret in step 3.

### 5. Download the outputs
- [ ] Download **`evaluation_results.json`** and **`confusion_matrix.png`** from the Colab file panel.
- [ ] Place both into this repo's **`outputs/`** folder.

### 6. Backfill the README
- [ ] From the repo root, run:
  ```bash
  python scripts/backfill_readme.py
  ```
- [ ] This replaces the `<!-- BACKFILL:accuracy -->`, `per_class`, `confusion_matrix`, and `samples` blocks in `README.md` with real tables. (It's idempotent — safe to re-run.)
- [ ] Manually fill the two analysis blocks (`wrong_predictions_analysis`, `intended_vs_learned`) using `scripts/error_analysis.py` output.

### 6b. (Optional but recommended) export per-example confidences
The first run exports only aggregate metrics + the misclassified rows, so the
**confidence calibration** stretch (`scripts/calibration.py`) and the full
**sample-classifications** table can't be filled. To unlock both, add ONE cell at
the end of Section 6 before re-running it, then re-download `evaluation_results.json`:

```python
import json, numpy as np
# `probs` = softmax over the test set (N x 3); `y_true`, `y_pred` = label ids; `texts` = test texts
conf = probs.max(axis=1)
per_example = [
    {"text": t, "true": ID2LABEL[int(a)], "pred": ID2LABEL[int(p)],
     "confidence": float(c), "correct": bool(a == p)}
    for t, a, p, c in zip(texts, y_true, y_pred, conf)
]
results["fine_tuned"]["per_example"] = per_example          # for calibration.py
results["fine_tuned"]["wrong_examples"] = [e for e in per_example if not e["correct"]]
results["fine_tuned"]["sample_classifications"] = per_example[:5]  # for the README samples table
json.dump(results, open("evaluation_results.json", "w"), indent=2)
```
Then re-run `python scripts/backfill_readme.py` and `python scripts/calibration.py`.

### 7. Record the demo
- [ ] Follow **`DEMO_SCRIPT.md`** to record the 3–5 minute walkthrough.

---

**Done when:** `README.md` shows real accuracy/F1 tables (no `BACKFILL` placeholders left in the auto-filled blocks), `outputs/` contains both artifacts, and the demo is recorded.
