# TakeMeter

**A discourse-quality classifier for music talk.** Given a post or comment from r/LetsTalkMusic or r/indieheads, TakeMeter sorts it into one of three mutually exclusive labels — **argument**, **opinion**, **reaction** — so a downstream tool can surface substantive debate and de-prioritize drive-by takes.

Built by fine-tuning `distilbert-base-uncased` on a 360-post labeled corpus (240 clean exemplars + 120 deliberately adversarial boundary cases), and benchmarked against a Groq `llama-3.3-70b-versatile` zero-shot baseline.

🎥 **Demo video (3–5 min):** https://www.loom.com/share/ad6a6d12c492400a9392ea2f53579e98

> **Metrics note.** Training + evaluation were run **locally** (CPU) end-to-end — every number in the *Full Evaluation Report* below is real, auto-inserted from `outputs/evaluation_results.json` via `scripts/backfill_readme.py`. **No metrics in this README are invented.** Per-example confidences, the calibration curve, and the sample table are all populated from that run. (The same pipeline also runs on Colab — see [`RUN_ON_COLAB.md`](RUN_ON_COLAB.md).)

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

**Shipped corpus: 360 fully-disclosed synthetic posts, in two layers.** (1) **240 clean exemplars** (80/class) that sit squarely inside each label, and (2) **120 deliberately adversarial boundary cases** (40/class, `data/synth_hard.csv`) engineered to *surface-resemble a neighboring class* but labeled by the structural rule — e.g. fig-leaf opinions that name a real fact which doesn't establish the verdict, reactions that name a technique as the *cause of a feeling*, and arguments wrapped in casual/hyperbolic framing. The hard layer exists specifically to make the task non-trivial. All rows validated (`scripts/validate_dataset.py`; **passed, no issues**). Combined file: `data/takemeter_dataset.csv` (columns `text,label,notes,source`).

### Labeling process
1. Generate clean per-class exemplars with the locked taxonomy in-prompt (`scripts/gen_synth_*`), then author the 120 hard boundary cases against the delete-the-clause rule.
2. Label at generation time; tag `source = synthetic` (fully disclosed — see §9).
3. Assemble + balance (`scripts/build_dataset.py`), then validate/audit: enforce label set, dedupe, length, and class balance.
4. (Had scraping worked: LLM **pre-label** each scraped row, then human-review every one. No scraped rows exist, so no pre-labeled real rows exist — disclosed for transparency.)

### Label distribution (real counts)

| label | clean | hard | total | source |
|----------|------:|------:|------:|-----------------------|
| argument | 80 | 40 | 120 | synthetic (disclosed) |
| opinion | 80 | 40 | 120 | synthetic (disclosed) |
| reaction | 80 | 40 | 120 | synthetic (disclosed) |
| **total**| **240** | **120** | **360** | 0 scraped / 360 synthetic |

Balanced 120/120/120 on purpose (so training sees enough **argument** and enough hard boundary signal); the natural ~50/30/20 imbalance is handled in *evaluation* via macro-F1 + per-class metrics. Split: stratified **70/15/15** train/val/test, `random_state=42` (train=252, val=54, test=54; the evaluator reproduces the exact test rows — verified zero overlap with train).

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
| epochs | **3** | Enough to converge on the 252-example train slice without overfitting a 67M-param model to a small corpus; more epochs risk memorizing synthetic phrasing. |
| learning rate | **2e-5** | The standard, well-behaved fine-tuning LR for BERT-family models; avoids catastrophic forgetting of pretrained representations. |
| train batch size | **16** | Fits a T4 at `max_length=256` with headroom and gives stable gradient estimates on a small dataset. |

These are overridable via CLI flags (`--epochs`, `--lr`, `--batch_size`).

---

## 5. Baseline (Groq zero-shot)

`scripts/baseline_groq.py` prompts **`llama-3.3-70b-versatile`** (via the `groq` SDK, pinned `groq==0.15.0`) with the full label definitions and asks for one of `argument / opinion / reaction` — **no fine-tuning**. House conventions: `GROQ_API_KEY` loaded via `python-dotenv`, validated non-empty and not `your_key_here`; every Groq call wrapped in `try/except`; `.env` never committed.

**How results are collected:** `scripts/run_baseline.py` runs the baseline over the **same** held-out test split as the fine-tuned model (reusing `evaluate.load_test_split`, so identical rows) and merges both models' metrics into `outputs/evaluation_results.json`.

**What actually happened:** the baseline scored a **perfect 1.000 macro-F1 (100% accuracy, 0/54 unparseable)** — even on the 120-case adversarial layer. The fine-tuned model landed at 0.981. So the pre-registered "fine-tune must beat baseline by ≥ +0.10 macro-F1" target was **not met** (the baseline can't be beaten when it's already perfect). That outcome is the report's central finding, analyzed in *Intended-vs-learned* below: synthetic posts — even lexically confusable ones — stay *pragmatically* unambiguous to a frontier LLM, so this corpus cannot demonstrate fine-tuning's value.

---

## 6. How to run (quickstart)

### A. Train + evaluate on Colab (GPU option)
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

python scripts/build_dataset.py --per-class-cap 120   # assemble + balance -> data/takemeter_dataset.csv
python scripts/validate_dataset.py      # gate: schema, >=200 rows, balance
python scripts/train.py                 # fine-tune DistilBERT -> ./model/
python scripts/evaluate.py              # fine-tuned metrics + per-example -> outputs/evaluation_results.json
python scripts/run_baseline.py          # Groq baseline on the SAME test split, merged into the JSON
python scripts/calibration.py           # reliability curve -> outputs/calibration.png
python scripts/error_analysis.py        # systematic error patterns -> outputs/error_patterns.md
python scripts/backfill_readme.py       # fill the BACKFILL blocks below
```
This exact sequence produced the numbers in the report below (locally, CPU, ~1 min train).

### C. Gradio app (interactive demo)
```bash
python app.py
```
Paste a post; the app returns the predicted **label + confidence** across all three classes. See [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md) for the demo storyboard.

---

## 7. Stretch features
- **Groq zero-shot baseline** with the full taxonomy in-prompt, for a real fine-tuned-vs-prompted comparison.
- **Gradio app** (`app.py`) with per-class confidence output.
- **Confidence calibration** report (`scripts/calibration.py`, → `outputs/calibration.png`). _Run on the real predictions: **ECE = 0.455**, and the model is **underconfident** — 98.1% accurate but only ~0.53 mean top-class confidence. A 90%-confident prediction was **not** more reliable than a 60%-confident one (both bins 100% accurate). Takeaway: on this corpus the softmax score is **not** a trustworthy ranking signal — a real, reportable calibration finding._
- **Automated error analysis** (`scripts/error_analysis.py` → `outputs/error_patterns.md`). _On the real run the lone test error is `reaction → opinion` — a short, pure-affect post ("obsessed obsessed obsessed…") the model under-confidently (0.44) read as a verdict. The single miss is itself the headline: even 120 adversarial cases barely dented the trained model._
- **Idempotent README backfill** (`scripts/backfill_readme.py`) so metrics flow from the Colab run into this report without hand-editing.
- **Test suite** (`tests/`) covering dataset validation and the baseline prompt builder.

---

## 8. Spec reflection
- **One way the spec helped:** the spec's insistence on **macro-F1 + per-class argument recall** (not accuracy) shaped the entire evaluation design. Because the natural distribution is ~50/30/20, an accuracy-only target would have let us ship a model that ignores the rare, highest-value **argument** class. The spec's metric choice is the reason we report a full per-class table and a confusion matrix with attention to the argument↔opinion cell.
- **One way we diverged:** the spec assumed a **scraped** corpus. Reddit returned 403 on every anonymous endpoint, so rather than fabricate data we diverged to a **fully-disclosed synthetic corpus** — and then, when a first run scored ~100% on both models, added a **120-case adversarial layer** to make the task harder. Even that wasn't enough: the zero-shot baseline still hit 100%, which taught us the real lesson — synthetic text is *pragmatically* unambiguous to a strong LLM no matter how lexically confusable, so only genuine scraped data (the OAuth path, scaffolded in `scripts/scrape_reddit.py`) can make the fine-tune-vs-baseline comparison informative. The divergence is disclosed in the `source` column and here.

---

## 9. AI usage (disclosed)

**Disclosure up front:** the training corpus is **100% LLM-generated synthetic data** (360 rows: 240 clean + 120 adversarial boundary cases), labeled with LLM assistance against the locked taxonomy and then validated/audited. This is disclosed in the dataset's `source` column (`synthetic`) and throughout this README. No scraped/real rows exist (Reddit 403 on anonymous endpoints).

1. **Synthetic data generation + labeling (two layers).**
   - *What I gave it:* the locked taxonomy (definitions, decision signals, hardest-edge rule), per-class generation instructions for 240 clean exemplars, then a second pass asking for 120 *adversarial* boundary cases (fig-leaf opinions, technique-as-feeling reactions, hyperbole-wrapped arguments) — each labeled by the structural rule despite resembling a neighbor.
   - *What it produced:* 240 clean + 120 hard posts, each with a proposed label.
   - *What I changed/overrode:* ran `scripts/validate_dataset.py` (label set, length, dedup, balance → **passed**); borderline "argument" generations that failed the delete-the-clause test were corrected to `opinion`/`reaction`. The whole corpus is tagged `source=synthetic`.

2. **Local fine-tune + baseline pipeline (with bug fixes I caught).**
   - *What I gave it:* a request to run the full pipeline locally and report honest metrics.
   - *What it produced:* a first run that hid two real defects — `train.py`/`evaluate.py` used **different** splits (a leakage bug), and `evaluate.py`/`error_analysis.py`/`backfill_readme.py` read JSON keys that didn't match the notebook's output.
   - *What I changed/overrode:* fixed `evaluate.py` to replay train.py's exact two-stage split (verified 54/54 identical test rows, zero overlap), added per-example confidence export, corrected the JSON keys, and added `scripts/run_baseline.py` so the Groq baseline scores the identical test rows. Only then did I trust the numbers.

3. **Taxonomy stress-testing (pre-annotation).**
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
| Fine-tuned DistilBERT | supervised fine-tune | 98.1% |
| llama-3.3-70b-versatile | zero-shot prompt (Groq) | 100.0% |

<!-- /BACKFILL:accuracy -->

### Per-class precision / recall / F1

<!-- BACKFILL:per_class -->

**Fine-tuned DistilBERT**

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| argument | 1.000 | 1.000 | 1.000 | 18 |
| opinion | 0.947 | 1.000 | 0.973 | 18 |
| reaction | 1.000 | 0.944 | 0.971 | 18 |

**llama-3.3-70b-versatile (zero-shot baseline)**

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| argument | 1.000 | 1.000 | 1.000 | 18 |
| opinion | 1.000 | 1.000 | 1.000 | 18 |
| reaction | 1.000 | 1.000 | 1.000 | 18 |

<!-- /BACKFILL:per_class -->

### Confusion matrix (fine-tuned, rows = true, cols = pred)

<!-- BACKFILL:confusion_matrix -->

| true \ pred | argument | opinion | reaction |
| --- | --- | --- | --- |
| **argument** | 18 | 0 | 0 |
| **opinion** | 0 | 18 | 0 |
| **reaction** | 0 | 1 | 17 |

<!-- /BACKFILL:confusion_matrix -->

![Confusion matrix](outputs/confusion_matrix.png)

### Sample classifications

<!-- BACKFILL:samples -->

| Text | True | Predicted | Confidence |
| --- | --- | --- | --- |
| Daft Punk's 'Discovery' sounds the way it does because they sampled obscure 70s and 80s disco and funk records and filt… | argument | argument | 0.64 |
| 'Thriller' still bangs because of the rhythm section discipline: Quincy Jones kept the arrangements sparse so each elem… | argument | argument | 0.64 |
| Talk Talk's 'Spirit of Eden' basically invented post-rock by recording hours of improvisation in a darkened studio and … | argument | argument | 0.63 |
| obsessed obsessed obsessed cannot stop playing this. | reaction | opinion | 0.44 |

<!-- /BACKFILL:samples -->

> **Reading this table.** The first three rows are correctly-classified `argument` posts. Take row 1 (Daft Punk's *Discovery*): the model is right and the prediction is *reasonable* because the post names a falsifiable mechanism (sampling + filtering specific disco/funk records) that load-bears the verdict — exactly the structural signal the `argument` label is meant to capture. Note the modest confidences (~0.64): the model is **accurate but underconfident** (see calibration). The last row is the single miss, analyzed next.

### Three analyzed wrong predictions

<!-- BACKFILL:wrong_predictions_analysis -->
**Honest caveat: even with 120 adversarial boundary cases in the corpus, the fine-tuned model made only _one_ error on the 54-row test set (the Groq baseline made zero), so there are not three to analyze.** That single miss — and the *absence* of the others — is the most informative result in this report (see the reflection below).

**The one misclassification** (surfaced by `scripts/error_analysis.py` → `outputs/error_patterns.md`):

| # | Text | True | Predicted | Conf. | Diagnosis |
|---|------|------|-----------|------:|-----------|
| 1 | *"obsessed obsessed obsessed cannot stop playing this."* | `reaction` | `opinion` | 0.44 | A short burst of **pure affect** with **no rankable verdict** — textbook `reaction`. The model read the intensity ("obsessed… cannot stop") as an evaluative judgment and called it `opinion`. Crucially it was **barely confident (0.44)** — it *knew* it was unsure. The error is a length/affect artifact: with no named object or comparison, the only signal is emotional register, which overlaps `opinion`'s confident tone. |

- **Which boundary?** `reaction → opinion` (the confusion matrix's only off-diagonal cell). `argument` is classified perfectly (F1 = 1.000); the slip is at the affect/verdict line, not the argument line the taxonomy worried about most.
- **Why is that boundary hard?** A very short post strips away the structural cues (named technique, comparison, support clause) the model relies on, leaving only tone — and raw enthusiasm reads like a strong opinion. `error_analysis.py` confirms the error skews **short** with a `raw_affect` lexical signature.
- **Labeling or data problem?** Not a labeling inconsistency — the row is correct per the rule. It's a **representation** limit: ultra-short affect posts give the 67M-param model little to grip.
- **Why aren't there three errors to show?** Because we *tried* to manufacture them — 120 cases engineered to surface-resemble neighbors — and the trained model still got 53/54 right while the 70B baseline got 54/54. The synthetic task simply isn't hard enough, diagnosed next.
<!-- /BACKFILL:wrong_predictions_analysis -->

### Intended-vs-learned reflection

<!-- BACKFILL:intended_vs_learned -->
**Headline finding: the zero-shot Groq baseline scored a perfect 100.0% — even on the 120 adversarial boundary cases — while the fine-tuned DistilBERT landed at 98.1%.** Fine-tuning added *no* measurable value, and a deliberate second attempt to make the task harder didn't change that. The result is a finding about the **data**, not the model.

**What I intended the model to learn.** A three-way decision surface separating a *load-bearing, falsifiable* musical claim (`argument`) from a confident-but-unsupported verdict (`opinion`) from terminal affect (`reaction`) — with the deliberately-planted fig-leaf opinions and technique-as-feeling reactions as the trap.

**What it actually learned.** It learned `argument` perfectly (F1 = 1.000) — including the fig-leaf opinions it correctly did *not* promote — and separated `opinion`/`reaction` cleanly except for one ultra-short affect post. So the structural rule mostly *did* transfer. But it learned it with low confidence (mean ~0.53; see calibration), which tells us the decision surface is shallow — good enough to argmax-classify clean synthetic text, not deeply internalized.

**Against the §6 success thresholds:**

| # | Threshold | Result | Met? |
|---|-----------|--------|------|
| 1 | Macro-F1 ≥ 0.75 | **0.981** | ✅ |
| 2 | Accuracy ≥ 0.80 | **0.981** | ✅ |
| 3 | Argument F1 ≥ 0.70 **and** recall ≥ 0.75 | F1 **1.000**, recall **1.000** | ✅ |
| 4 | **Beat Groq baseline by ≥ +0.10 macro-F1** | baseline = 1.000 → fine-tune is **−0.019** | ❌ |
| 5 | Ship floor (macro-F1 ≥ 0.70, argument recall ≥ 0.70) | clears it | ✅ |

Criteria 1–3 and 5 pass; **criterion 4 fails outright** — and it is the one that mattered. A 100%-scoring baseline means the task, *as posed by this dataset*, is too easy to justify a fine-tune.

**Root cause (not leakage).** The evaluator replays train.py's exact two-stage split (verified: 54/54 identical test rows, **zero overlap** with train), and the lone low-confidence error proves the model didn't just memorize. The ceiling is **task difficulty**: I engineered 120 cases to be *lexically* confusable (a real fact that doesn't establish the verdict; a technique named as a feeling), but they remain *pragmatically* unambiguous — a frontier 70B model reasons through the fig-leaf every time. Surface confusion ≠ semantic difficulty.

**So what would make this informative?** Genuine scraped posts (the Reddit-OAuth path, scaffolded in `scripts/scrape_reddit.py`). Real discourse carries the things synthetic data can't fake: sarcasm, in-jokes, context-dependent takes, typo-ridden mixed posts, and the natural ~50/30/20 imbalance. *That* is where a 67M-param specialist might finally diverge from — and possibly rival, at a fraction of the inference cost — the 70B LLM. This run can't answer that question; what it *does* prove is that the whole pipeline (split integrity, training, baseline parity, calibration, error analysis) is correct and ready for real data.
<!-- /BACKFILL:intended_vs_learned -->

---

## Success thresholds (recap)
1. Macro-F1 ≥ 0.75 (primary gate) · 2. Accuracy ≥ 0.80 · 3. Argument F1 ≥ 0.70 **and** recall ≥ 0.75 (non-negotiable) · 4. Beat Groq baseline by ≥ +0.10 macro-F1 · 5. Ship floor: macro-F1 ≥ 0.70 **and** argument recall ≥ 0.70 (below the 0.75 target but above the floor ships with a documented limitation). Human Cohen's kappa on a 100-post double-labeled subset is reported as the practical ceiling.
