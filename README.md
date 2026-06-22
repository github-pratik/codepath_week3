# TakeMeter

**A discourse-quality classifier for music talk.** Given a post or comment from r/LetsTalkMusic or r/indieheads, TakeMeter sorts it into one of three mutually exclusive labels — **argument**, **opinion**, **reaction** — so a downstream tool can surface substantive debate and de-prioritize drive-by takes.

Built by fine-tuning `distilbert-base-uncased` on a 240-post labeled corpus, and benchmarked against a Groq `llama-3.3-70b-versatile` zero-shot baseline.

> **Metrics note.** The Colab training run is **complete** — every number in the *Full Evaluation Report* below is real, auto-inserted from `outputs/evaluation_results.json` via `scripts/backfill_readme.py`. **No metrics in this README are invented.** (Two views — full per-example sample confidences and the calibration curve — await one extra export cell; flagged inline.)

---

## 1. Community choice + reasoning

**r/LetsTalkMusic + r/indieheads.** They are the two canonical "talk about music seriously" subreddits, and they sit at complementary ends of one discourse spectrum — which is what makes them a clean *single* corpus rather than two unrelated sources.

- **r/LetsTalkMusic** bans low-effort posts and rewards long-form analysis (production breakdowns, genre-lineage debates). It supplies the high-effort **argument** class that every other music sub starves.
- **r/indieheads** is release-driven and fast (daily threads, `[FRESH]` reaction chains). It supplies the **opinion** and **reaction** mass.

Both share the same vocabulary (artists, labels, genres, production terms), so labels transfer between them. Narrower single-artist subs and r/popheads skew almost entirely to **reaction** and never teach **argument**; r/music is too meme-driven. This pair is the sweet spot — shared domain language, natural class diversity, abundant data, and a label that *matters* downstream (surfacing high-quality threads, ranking comments, moderation triage).

---

## 2. Label taxonomy

Three mutually exclusive labels. **Order is fixed** and defines `label2id`: `argument=0, opinion=1, reaction=2`. Full locked taxonomy in [`project_spec.md`](project_spec.md).

### argument
A claim about music backed by a **load-bearing, specific, checkable** reason — a named musical element (production, structure, instrumentation, lyrics, mix), an identifiable comparison, or real evidence (dates, charts, influence chains) — such that the verdict would be *meaningfully undermined* if that concrete clause turned out to be false.

1. *"Hot take but Radiohead's 'Kid A' aged better than 'OK Computer' specifically because of the production. OKC still leans on conventional rock dynamics — verse, chorus, big guitar payoff. Kid A buries the guitars, runs Thom's vocals through the ondes Martenot and heavy filtering, and lets the rhythm section drive (see 'The National Anthem' detuned bassline and the free-jazz horn breakdown). That structural choice is why it doesn't sound dated 25 years later."*
2. *"People sleep on how much of the 'indie sleaze' revival is just rediscovering DFA Records' production. Compare the LCD Soundsystem 'Sound of Silver' drum mix to the new Dare album — same long live-room decay, same cowbell-forward percussion, same trick of letting a single synth arp run 90 seconds before the vocal. It's a literal engineering lineage you can trace through James Murphy."*

### opinion
A confident value judgment — "overrated," "their best," "mid," "better than X" — asserted **without** load-bearing falsifiable support, including verdicts propped up only by vague restatements or by facts that don't actually establish the aesthetic conclusion.

1. *"Honestly Tame Impala peaked with Lonerism and everything after is overrated. Currents is fine I guess but it's nowhere near as good. Fight me."*
2. *"Mac DeMarco is overrated, his songs all sound the same and the production is lazy."*

### reaction
An immediate emotional response to a specific song/album/show/news — a feeling reported in the moment — with **essentially no rankable verdict**, *even if a concrete musical detail is named as the cause of the feeling*.

1. *"JUST got back from the Wednesday show and I am SHAKING. When they closed with 'Bull Believer' the whole room lost it, I have never screamed like that in my life. No thoughts left, just static."*
2. *"the way Charli sidechains the whole mix to the kick on the second drop of 'Von dutch' live — I felt it in my chest, couldn't breathe, on repeat since 😭"*

**Hardest edge — the thin-justification take.** A post can *look* argued (it has "because"-clauses or a named technique). Label **argument** only if a support clause is *load-bearing and falsifiable* (delete it and the verdict loses support), the thesis is debatable *on those facts*, it's not a blanket universal ("all his songs"), comparisons give a functional *why*, and the purpose isn't pure venting. Tie-breaker: *"Could a disagreeing fan cite a counter-fact, or only say 'no it isn't'?"*

---

## 3. Data collection

**Intended source: scrape both subreddits.** `scripts/scrape_reddit.py` (urllib + pandas) targets `top.json?t=year` and `comments.json` for each sub, strips URLs/markdown, drops `[deleted]`/`[removed]`/empty, keeps 40–600-char items, deduplicates, polite `Mozilla/5.0 TakeMeter/1.0` UA + 2 s delay.

**What happened (disclosed):** Reddit returned **HTTP 403 on all four endpoints** (anti-bot / unauthenticated denial) — the expected block scenario. Per the no-fabrication rule we did **not** invent scraped rows: `data/raw_scraped.csv` holds only a header (0 data rows), and the scraper is preserved/re-runnable if an OAuth path is added.

**Shipped corpus: 240 fully-disclosed synthetic posts.** Generated to exercise the taxonomy (including the hard boundaries) and labeled against the locked rules at generation time, then validated (`scripts/validate_dataset.py`; auditor verdict: **passed, no issues**). Combined file: `data/takemeter_dataset.csv` (columns `text,label,notes,source`).

### Labeling process
1. Generate candidate posts per class with the locked taxonomy in-prompt (`gen_synth_*` scripts).
2. Label at generation time; tag `source = synthetic` (fully disclosed — see §9).
3. Validate/audit: enforce label set, dedupe, length, and class balance.
4. (Had scraping worked: LLM **pre-label** each scraped row, then human-review every one. No scraped rows exist, so no pre-labeled real rows exist — disclosed for transparency.)

### Label distribution (real counts)

| label | count | source |
|----------|------:|-----------------------|
| argument | 80 | synthetic (disclosed) |
| opinion | 80 | synthetic (disclosed) |
| reaction | 80 | synthetic (disclosed) |
| **total**| **240** | 0 scraped / 240 synthetic |

Balanced 80/80/80 on purpose (so training sees enough **argument**); the natural ~50/30/20 imbalance is handled in *evaluation* via macro-F1 + per-class argument metrics. Split: stratified **70/15/15** train/val/test, `random_state=42`.

### Three difficult-to-label examples
1. **"Mac DeMarco is overrated, his songs all sound the same and the production is lazy."** → **opinion.** Two reason-clauses, but "sound the same" is a blanket universal and "lazy" a vague restatement — delete them and "overrated" stands on confidence alone. A disagreeing fan can only say "no it isn't."
2. **"…Charli sidechains the whole mix to the kick on the second drop of 'Von dutch' live — I felt it in my chest, couldn't breathe, on repeat since."** → **reaction.** Names a real falsifiable technique, but as the *cause of a feeling*, not in support of a thesis. Necessary-but-not-sufficient rule applies.
3. **"Kid A aged better than OK Computer specifically because of the production… ondes Martenot… 'The National Anthem' detuned bassline."** → **argument.** Comparative verdict with a *specific functional why* (named instruments/track, falsifiable production mechanism), not "more ambitious."

---

## 4. Fine-tuning approach

- **Base model:** `distilbert-base-uncased` — small, fast, fine-tunes comfortably on a single T4; strong enough for a 3-way text classification task this size.
- **Head:** `DistilBertForSequenceClassification`, `num_labels=3`, with `label2id`/`id2label` pinned to the locked order.
- **Tokenization:** distilbert tokenizer, `max_length=256` (comfortably covers the 40–600-char posts).
- **Trainer:** Hugging Face `Trainer` on the stratified 70/15/15 split (`random_state=42`).
- **Script:** `scripts/train.py` (saves model + tokenizer to `./model/`).

### Hyperparameters (and why)
| hyperparameter | value | rationale |
|---|---|---|
| epochs | **3** | Enough to converge on a 168-example train slice without overfitting a 66M-param model to a small corpus; more epochs risk memorizing synthetic phrasing. |
| learning rate | **2e-5** | The standard, well-behaved fine-tuning LR for BERT-family models; avoids catastrophic forgetting of pretrained representations. |
| train batch size | **16** | Fits a T4 at `max_length=256` with headroom and gives stable gradient estimates on a small dataset. |

These are overridable via CLI flags (`--epochs`, `--lr`, `--batch_size`).

---

## 5. Baseline (Groq zero-shot)

`scripts/baseline_groq.py` prompts **`llama-3.3-70b-versatile`** (via the `groq` SDK, pinned `groq==0.15.0`) with the full label definitions and asks for one of `argument / opinion / reaction` — **no fine-tuning**. House conventions: `GROQ_API_KEY` loaded via `python-dotenv`, validated non-empty and not `your_key_here`; every Groq call wrapped in `try/except`; `.env` never committed.

**How results are collected:** the evaluation step runs the baseline over the same held-out test split as the fine-tuned model and writes both models' metrics into `outputs/evaluation_results.json`. The baseline is expected to land ~0.55–0.65 macro-F1 (it over-calls *argument* on confidently-worded opinions and confuses opinion/reaction); the fine-tuned model must beat it by **≥ +0.10** absolute macro-F1.

---

## 6. How to run (quickstart)

### A. Train + evaluate on Colab (recommended)
The full pipeline lives in [`notebook/TakeMeter.ipynb`](notebook/TakeMeter.ipynb). See [`RUN_ON_COLAB.md`](RUN_ON_COLAB.md) for the foolproof checklist. Short version:
1. Open the notebook in Colab, set runtime to **T4 GPU**.
2. Upload `data/takemeter_dataset.csv`; add `GROQ_API_KEY` as a Colab secret.
3. Run Sections 0–6 (setup → train → baseline → evaluate → plots).
4. Download `evaluation_results.json` and `confusion_matrix.png` into `outputs/`.
5. Run `python scripts/backfill_readme.py` to fill the report below.

### B. Local scripts
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your real GROQ_API_KEY in .env

python scripts/train.py                 # fine-tune DistilBERT -> ./model/
python scripts/baseline_groq.py "some post text here"   # one-off baseline call
python scripts/evaluate.py              # both models -> outputs/evaluation_results.json
python scripts/error_analysis.py        # pull wrong predictions
python scripts/backfill_readme.py       # fill the BACKFILL blocks below
```

### C. Gradio app (interactive demo)
```bash
python app.py
```
Paste a post; the app returns the predicted **label + confidence** across all three classes. See [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md) for the demo storyboard.

---

## 7. Stretch features
- **Groq zero-shot baseline** with the full taxonomy in-prompt, for a real fine-tuned-vs-prompted comparison.
- **Gradio app** (`app.py`) with per-class confidence output.
- **Confidence calibration** report (`scripts/calibration.py`). _Status: implemented but not yet run — the current Colab export writes only aggregate metrics, not the per-example softmax confidences calibration needs. One extra notebook cell (dump `(confidence, correct)` per test row) unlocks it; tracked in `RUN_ON_COLAB.md`._
- **Automated error analysis** (`scripts/error_analysis.py`) focused on the argument↔opinion confusion cell. _Run against the real results: the lone test error is `opinion → argument` (see `outputs/error_patterns.md`). With only one miss there is no larger pattern to mine — itself a consequence of the too-clean synthetic corpus._
- **Idempotent README backfill** (`scripts/backfill_readme.py`) so metrics flow from the Colab run into this report without hand-editing.
- **Test suite** (`tests/`) covering dataset validation and the baseline prompt builder.

---

## 8. Spec reflection
- **One way the spec helped:** the spec's insistence on **macro-F1 + per-class argument recall** (not accuracy) shaped the entire evaluation design. Because the natural distribution is ~50/30/20, an accuracy-only target would have let us ship a model that ignores the rare, highest-value **argument** class. The spec's metric choice is the reason we report a full per-class table and a confusion matrix with attention to the argument↔opinion cell.
- **One way we diverged:** the spec assumed a **scraped** corpus. Reddit returned 403 on every endpoint, so rather than fabricate data we diverged to a **fully-disclosed synthetic corpus** (and balanced it 80/80/80 instead of mirroring the natural imbalance, to give the model enough argument signal). The divergence is disclosed in the `source` column and here; the scraper remains re-runnable.

---

## 9. AI usage (disclosed)

**Disclosure up front:** the training corpus is **100% LLM-generated synthetic data**, labeled with LLM assistance against the locked taxonomy and then validated/audited. This is disclosed in the dataset's `source` column (`synthetic`) and throughout this README. No scraped/real rows exist (Reddit 403).

1. **Synthetic data generation + labeling.**
   - *What I gave it:* the locked taxonomy (all three definitions, decision signals, and the hardest-edge-case rule) plus per-class generation instructions, including a quota of boundary cases.
   - *What it produced:* 240 candidate posts (80 per class) with a proposed label each.
   - *What I changed/overrode:* ran a validation/audit pass (`scripts/validate_dataset.py`) enforcing the label set, length window, dedup, and exact 80/80/80 balance; the auditor verdict was **passed / no issues**. Borderline generations that didn't clearly satisfy the load-bearing rule were corrected to `opinion`/`reaction` rather than left as `argument`.

2. **Taxonomy stress-testing (pre-annotation).**
   - *What I gave it:* the draft taxonomy and a request to attack the boundaries adversarially.
   - *What it produced:* 3 boundary-review passes surfacing posts that cleared the old one-clause "argument" gate, plus near-coin-flip opinion/reaction rankings.
   - *What I changed/overrode:* **materially tightened all three boundaries** (kept label names): added the delete-the-clause / load-bearing test, the falsifiable-premise≠falsifiable-thesis rule, the no-blanket-universals rule, the comparative functional-why subrule, persuade-vs-vent demotion, the bounded-superlative and affect-as-evidence rules, and folded the *reaction* class into the hardest-edge-case decision rule (it previously only adjudicated argument vs opinion). Added fused gold examples (Kid A, DFA, Charli sidechain).

---

## Full Evaluation Report

> Filled by `scripts/backfill_readme.py` from the completed Colab run (`outputs/evaluation_results.json`). All numbers below are real — **none are invented.**

### Headline accuracy

<!-- BACKFILL:accuracy -->

| Model | Method | Accuracy |
| --- | --- | --- |
| Fine-tuned DistilBERT | supervised fine-tune | 97.2% |
| llama-3.3-70b-versatile | zero-shot prompt (Groq) | 100.0% |

<!-- /BACKFILL:accuracy -->

### Per-class precision / recall / F1

<!-- BACKFILL:per_class -->

**Fine-tuned DistilBERT**

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| argument | 0.923 | 1.000 | 0.960 | 12.0 |
| opinion | 1.000 | 0.917 | 0.957 | 12.0 |
| reaction | 1.000 | 1.000 | 1.000 | 12.0 |

**llama-3.3-70b-versatile (zero-shot baseline)**

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| argument | 1.000 | 1.000 | 1.000 | 12.0 |
| opinion | 1.000 | 1.000 | 1.000 | 12.0 |
| reaction | 1.000 | 1.000 | 1.000 | 12.0 |

<!-- /BACKFILL:per_class -->

### Confusion matrix (fine-tuned, rows = true, cols = pred)

<!-- BACKFILL:confusion_matrix -->

| true \ pred | argument | opinion | reaction |
| --- | --- | --- | --- |
| **argument** | 12 | 0 | 0 |
| **opinion** | 1 | 11 | 0 |
| **reaction** | 0 | 0 | 12 |

<!-- /BACKFILL:confusion_matrix -->

![Confusion matrix](outputs/confusion_matrix.png)

### Sample classifications

<!-- BACKFILL:samples -->

| Text | True | Predicted | Confidence |
| --- | --- | --- | --- |
| D'Angelo's Voodoo is the greatest R&B album of all time, full stop, no argument. | opinion | argument | n/a |

<!-- /BACKFILL:samples -->

> **Note on this table.** The Colab run exported only the misclassified rows (not every test prediction), and without per-example softmax scores, so confidence reads `n/a` and only the single miss appears. The intended sample-classifications view — 3–5 posts with confidences plus one narrated correct example — needs the same one-cell export addition noted for calibration. For a live, per-class-confidence demo, run `python app.py` once the trained model is downloaded into `./model/`.

### Three analyzed wrong predictions

<!-- BACKFILL:wrong_predictions_analysis -->
**Honest caveat: the fine-tuned model made only _one_ error on the 36-post test set (the Groq baseline made zero), so there are not three to analyze.** That single miss is the most informative result in this report — see the reflection below for why "too few errors" is a problem, not a triumph.

**The one misclassification** (surfaced by `scripts/error_analysis.py` → `outputs/error_patterns.md`):

| # | Text | True | Predicted | Diagnosis |
|---|------|------|-----------|-----------|
| 1 | *"D'Angelo's Voodoo is the greatest R&B album of all time, full stop, no argument."* | `opinion` | `argument` | A **bounded superlative** ("greatest … of all time, full stop") with **zero load-bearing support** — textbook `opinion`. The model promoted it to `argument`, almost certainly because a named album plus an assertive, declarative register pattern-match the surface texture of argued posts. The irony: the phrase *"no argument"* literally contains the token "argument," and the post does the exact thing the taxonomy's hardest-edge rule warns about. |

- **Which boundary?** `opinion → argument` — 100% of the (one) error sits on the single hardest boundary the taxonomy anticipated. `reaction` is fully learned (F1 = 1.000, zero confusion); the model slips only when an *opinion sounds authoritative*.
- **Why is that boundary hard?** It is the only place where surface lexical cues (a named referent, confident register) point one way while the *load-bearing-reason* test points the other. The model leans on the surface cue.
- **Labeling or data problem?** Not a labeling inconsistency — the example is labeled correctly per the locked rule. It is a **data-distribution** problem: the synthetic corpus has too few opinion-posts-that-impersonate-arguments for the model to internalize the delete-the-clause test.
- **Why aren't there three errors to show?** Because the corpus is 100% synthetic and every post was generated to sit *squarely* inside one bucket. A clean test set leaves almost nothing to get wrong — the spec's own ">95% on a hard subjective task is suspicious" flag, diagnosed in the reflection.
<!-- /BACKFILL:wrong_predictions_analysis -->

### Intended-vs-learned reflection

<!-- BACKFILL:intended_vs_learned -->
**Headline finding: the zero-shot Groq baseline (100.0%) matched-and-beat the fine-tuned DistilBERT (97.2%).** Fine-tuning added *no* measurable value on this corpus. That is the central result, and it is a finding about the **data**, not the model.

**What I intended the model to learn.** A three-way decision surface where the hard part is `argument` vs `opinion` — separating a *load-bearing, falsifiable* musical claim from a confident-but-unsupported verdict, with `reaction` as terminal affect.

**What it actually learned.** On the synthetic test set it learned the surface almost perfectly: `reaction` is trivial for it, and it gets `argument`/`opinion` right except when an opinion wears the *costume* of an argument (a named referent + authoritative tone). Its one slip is exactly there. So the decision boundary it learned is partly **lexical** ("names a technique → argument") rather than the intended **structural** test ("is the reason load-bearing?"). The synthetic data never forced it to tell those apart often enough to learn the harder rule.

**Against the §6 success thresholds:**

| # | Threshold | Result | Met? |
|---|-----------|--------|------|
| 1 | Macro-F1 ≥ 0.75 | ≈ 0.972 | ✅ |
| 2 | Accuracy ≥ 0.80 | 0.972 | ✅ |
| 3 | Argument F1 ≥ 0.70 **and** recall ≥ 0.75 | F1 0.960, recall 1.000 | ✅ |
| 4 | **Beat Groq baseline by ≥ +0.10 macro-F1** | baseline = 1.000 → fine-tune is **−0.03** | ❌ |
| 5 | Ship floor (macro-F1 ≥ 0.70, argument recall ≥ 0.70) | clears it | ✅ |

Criteria 1–3 and 5 pass; **criterion 4 fails outright** — and it is the one that actually mattered. A 100%-scoring baseline means the task, *as posed by this dataset*, is too easy to justify a fine-tune.

**Root cause (not leakage).** Splits are stratified with `random_state=42` and are disjoint; the lone error proves the model did not simply memorize. The ceiling is **dataset difficulty**: posts authored to sit squarely in one bucket carry none of the real-world ambiguity (sarcasm, mixed takes, fig-leaf reasoning, the natural ~50/30/20 imbalance) that would let a specialized model out-perform a general LLM.

**So what would make this informative?** Real r/LetsTalkMusic + r/indieheads posts (the Reddit-OAuth path, scaffolded and ready). On genuinely ambiguous text the question becomes worth asking: can a 67M-param DistilBERT match a 70B LLM at a fraction of the inference cost? This synthetic run cannot answer that; it can only confirm the pipeline is correct end-to-end.
<!-- /BACKFILL:intended_vs_learned -->

---

## Success thresholds (recap)
1. Macro-F1 ≥ 0.75 (primary gate) · 2. Accuracy ≥ 0.80 · 3. Argument F1 ≥ 0.70 **and** recall ≥ 0.75 (non-negotiable) · 4. Beat Groq baseline by ≥ +0.10 macro-F1 · 5. Ship floor: macro-F1 ≥ 0.70 **and** argument recall ≥ 0.70 (below the 0.75 target but above the floor ships with a documented limitation). Human Cohen's kappa on a 100-post double-labeled subset is reported as the practical ceiling.
