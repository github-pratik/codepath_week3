# TakeMeter — Planning / Design Doc

*Discourse-quality classifier for music talk on r/LetsTalkMusic + r/indieheads.*
*Written before the model exists: this is the "what we intend to build and why" document. Metrics that require an actual training/baseline run are deliberately left to the Colab run and backfilled later — no invented numbers.*

Three mutually exclusive labels, fixed order (this order also fixes `label2id`):

```
argument = 0
opinion  = 1
reaction = 2
```

---

## 1. Community

**Choice:** r/LetsTalkMusic **+** r/indieheads.

These two subreddits are the canonical "talk about music seriously" spaces on Reddit, and they sit at *complementary* ends of the same discourse spectrum — which is exactly what makes them a clean training corpus for a discourse-quality classifier rather than two unrelated communities stapled together.

- **r/LetsTalkMusic** explicitly bans low-effort posts and rewards long-form analysis: production breakdowns, genre-lineage debates, "is this album overrated" threads. It supplies a dense vein of the high-effort **argument** class — the class a discourse-quality model most needs to learn and the one every other music sub starves.
- **r/indieheads** is faster-moving and release-driven: daily discussion threads, `[FRESH]` single-drop reaction chains, hype and disappointment in real time. It supplies the **opinion** and **reaction** mass that a balanced model needs and that LetsTalkMusic alone would under-represent.

Both share the same vocabulary (artists, labels, genres, production terms), so a label learned on one transfers to the other. Both are large and timezone-spread enough to scrape thousands of posts without bot/spam contamination.

**Why not the obvious alternatives.** Narrower single-artist subs and r/popheads stan culture skew overwhelmingly to **reaction** and would never teach the **argument** class. Broader r/music is too low-effort and meme-driven to contain enough analysis. This pair is the sweet spot: shared domain language, natural class diversity, abundant data, and — crucially — a label that *matters*. These communities live or die on whether comment sections are substantive debate or drive-by takes, so a working classifier has an obvious downstream use: surfacing high-quality threads, ranking comments, moderation triage.

---

## 2. Labels (with two examples each)

The full locked taxonomy lives in `project_spec.md`. The short version:

### argument
A claim about music backed by a **load-bearing, specific, checkable** reason — a named musical element (production, structure, instrumentation, lyrics, mix), an identifiable comparison, or real evidence (dates, charts, influence chains) — such that the verdict would be *meaningfully undermined* if that concrete clause turned out to be false.

1. *"Hot take but Radiohead's 'Kid A' aged better than 'OK Computer' specifically because of the production. OKC still leans on conventional rock dynamics — verse, chorus, big guitar payoff. Kid A buries the guitars, runs Thom's vocals through the ondes Martenot and heavy filtering, and lets the rhythm section drive (see 'The National Anthem' with that detuned bassline and the free-jazz horn breakdown). That structural choice is why it doesn't sound dated 25 years later."*
2. *"People sleep on how much of the 'indie sleaze' revival is just rediscovering DFA Records' production. Compare the LCD Soundsystem 'Sound of Silver' drum mix to the new Dare album — same long live-room decay, same cowbell-forward percussion, same trick of letting a single synth arp run for 90 seconds before the vocal enters. It's a literal engineering lineage you can trace through James Murphy."*

### opinion
A confident value judgment — "overrated," "their best," "mid," "better than X" — asserted **without** load-bearing falsifiable support, including verdicts propped up only by vague evaluative restatements or by checkable facts that don't actually establish the aesthetic conclusion.

1. *"Honestly Tame Impala peaked with Lonerism and everything after is overrated. Currents is fine I guess but it's nowhere near as good. Fight me."*
2. *"Mac DeMarco is overrated, his songs all sound the same and the production is lazy."* (the "reasons" — "sound the same," "lazy" — are restated opinions, not checkable referents)

### reaction
An immediate emotional response to a specific song/album/show/news — a feeling reported in the moment — with **essentially no rankable verdict attached**, *even if a concrete musical detail is named as the cause of the feeling*.

1. *"JUST got back from the Wednesday show and I am SHAKING. When they closed with 'Bull Believer' the whole room lost it, I have never screamed like that in my life. No thoughts left, just static."*
2. *"the way Charli sidechains the whole mix to the kick on the second drop of 'Von dutch' live — I felt it in my chest, couldn't breathe, on repeat since 😭"* (names a real technique, but it's the *cause* of a feeling, not a thesis)

---

## 3. Hard edge cases

The whole project is one boundary problem repeated three ways. We ran **3 adversarial stress-test passes before annotation** and materially tightened all three boundaries (label *names* stayed stable). Summary of what changed:

### 3a. argument vs opinion — the "thin-justification take" (the hardest one)
A post can *look* argued because it contains "because"-style clauses, real facts, or a named technique. Example on the border:

> *"Mac DeMarco is overrated, his songs all sound the same and the production is lazy."*

It has two "reason" clauses, yet neither names anything concrete and falsifiable — "sound the same" and "lazy" are restated opinions. **Decision rule:** classify as **argument** only if at least one support clause references a *specific, falsifiable* musical or contextual fact (named section/technique/instrument/mix choice at a locatable instance, a concrete comparison to an identifiable work, or real evidence — dates/charts/influence chains). The stress test raised the bar from "one falsifiable clause exists" to **load-bearing**:

- **Delete-the-clause test.** Remove the concrete clause; if the verdict still stands on its own confidence, the clause was decorative → opinion.
- **Falsifiable premise ≠ falsifiable thesis.** Checkable facts that merely *decorate* an unfalsifiable aesthetic verdict (warmth, ambition, masterpiece, "coldest") → opinion.
- **No blanket universals.** "All his songs / every track / always X" → opinion (only rebuttal is "no it isn't"); a technique at a *locatable instance* → argument.
- **Comparative subrule.** "X better than Y" needs a specific *functional why*, not "more ambitious / does more / better."
- **Persuade-vs-vent demotes.** Hot-take framing + dismissive closer + incidental concrete clause → opinion.

**Tie-breaker for annotators:** *"Could a fan who disagrees cite a counter-fact, or only say 'no it isn't'?"* Counter-fact possible *and* it bears on the verdict → argument; only contradiction → opinion.

### 3b. opinion vs reaction — emotionally-framed rankings
Near coin-flip before the stress test. Fixes:
- **Cold-re-read primacy.** If a rankable verdict about the *object* survives a week later, it's opinion; reaction is reserved for affect with no debatable verdict.
- **Bounded-superlative rule.** Superlative + comparison class ("best/most beautiful + ever / of all time / of the year / of their catalog") = ranking → opinion. A bare intensifier ("so good," "unreal") stays reaction.
- **Affect-as-evidence converts.** A feeling deployed as the *ground* for a verdict ("on repeat three days, therefore their best") → opinion.

### 3c. argument vs reaction — the previously unaddressed border
An emotional post that names a real technique but asserts no verdict. Fixes:
- A falsifiable detail is **necessary-but-not-sufficient** for argument; argument also requires a *standing evaluative/explanatory thesis*.
- **Primary-function tie-breaker:** narration-of-experience → reaction even with a checkable detail.
- **Litmus:** *"Could you disagree with the WRITER, or only with reality?"* If you'd only be correcting a fact (not contesting a take), it's reaction.

---

## 4. Data collection plan

**Primary plan: scrape both subreddits.** `scripts/scrape_reddit.py` (urllib + pandas) hits four endpoints — `top.json?t=year&limit=100` and `comments.json?limit=100` for each of r/LetsTalkMusic and r/indieheads — strips URLs/markdown, drops `[deleted]`/`[removed]`/empty, keeps 40–600-char items, and deduplicates. Polite `Mozilla/5.0 TakeMeter/1.0` UA, 2 s delay between requests.

**What actually happened (disclosed honestly): Reddit blocked every public `.json` request with HTTP 403** (anti-bot / unauthenticated-access denial). All four endpoints failed even with the descriptive UA and delay. This is the *expected* block scenario. Per the no-fabrication rule, **we did not invent scraped rows** — `data/raw_scraped.csv` contains only a header (`text,source`, 0 data rows), and the scraper is preserved and re-runnable if Reddit access is restored or an OAuth path is added.

**Fallback that we actually shipped: a fully-disclosed synthetic corpus, in two layers.** We generated **240 clean exemplars** (`scripts/gen_synth_*.py`, 80/class) plus **120 adversarial boundary cases** (`data/synth_hard.csv`, 40/class) engineered to surface-resemble a neighbor class but labeled by the structural rule, then assembled + balanced (`scripts/build_dataset.py`) and validated (`scripts/validate_dataset.py`). The hard layer was added after a first run scored ~100% on both models — to make the task non-trivial. The combined file is `data/takemeter_dataset.csv` with columns `text,label,notes,source`.

**Final label distribution (real counts):**

| label | count | source |
|----------|------:|-----------------------|
| argument | 120 (80 clean + 40 hard) | synthetic (disclosed) |
| opinion | 120 (80 clean + 40 hard) | synthetic (disclosed) |
| reaction | 120 (80 clean + 40 hard) | synthetic (disclosed) |
| **total**| **360** | 0 scraped / 360 synthetic |

A perfectly balanced 120/120/120 is *not* the natural Reddit distribution (which skews ~50/30/20 opinion/reaction/argument). We balanced on purpose so the model gets enough **argument** and enough hard-boundary signal during training; the class imbalance reality is instead handled in *evaluation* by reporting macro-F1 and per-class metrics (see §5). The auditor verdict: **passed, no issues**.

**Split:** stratified **70/15/15** train/val/test with a fixed `random_state=42` (`scripts/train.py`).

---

## 5. Evaluation metrics + why

**Accuracy alone is misleading.** The three classes are inherently imbalanced in the wild (~50% opinion / 30% reaction / 20% argument). A majority-class predictor would post a deceptively healthy ~50% accuracy while being useless, and accuracy lets strong performance on the easy/abundant reaction & opinion classes mask total failure on argument.

- **Headline metric: macro-F1.** Weights all three classes equally, so the rare argument class counts as much as the common ones and the majority-class shortcut is penalized.
- **Single most important per-class metric: ARGUMENT RECALL** (and its F1). Argument is both the rarest class *and* the highest downstream value — the entire point of a discourse-quality classifier is to surface substantive, reasoned posts, so missing real arguments (false negatives) is the most costly error. Argument precision matters too (thin opinions mislabeled as arguments pollute the "high-quality" bucket), but recall is prioritized.
- **We also report:** overall accuracy, a full per-class precision/recall/F1 table, and a **confusion matrix** — with specific attention to the **argument↔opinion** cell, since that boundary (the thin-justification edge case) is where both the model and human annotators disagree most.
- **Human ceiling:** Cohen's kappa on a 100-post double-labeled subset, reported as the practical ceiling. If the model's macro-F1 approaches that kappa, the residual gap is genuine task ambiguity, not model error.

---

## 6. Definition of success (specific thresholds)

All on a held-out test set: our shipped split is the 15% test slice (54 rows) of the 360-post set, stratified, `random_state=42`, verified disjoint from train.

1. **Macro-F1 ≥ 0.75** — primary acceptance gate.
2. **Overall accuracy ≥ 0.80.**
3. **Argument F1 ≥ 0.70 with argument recall ≥ 0.75** — non-negotiable (rare, high-value class).
4. **Beat the Groq zero-shot baseline by ≥ +0.10 absolute macro-F1.** Baseline (Llama-3.x prompted with these definitions, no fine-tuning) is expected ~0.55–0.65, because it over-calls *argument* on confidently-worded opinions and confuses opinion/reaction. _(Actual outcome: this prediction was wrong — on the synthetic corpus the baseline scored a perfect 1.000 macro-F1, so this criterion could not be met. See README §Intended-vs-learned for the analysis.)_
5. **"Useful" floor:** macro-F1 ≥ 0.70 **AND** argument recall ≥ 0.70 is the minimum to ship. Between the floor and the 0.75 target → ships *with a documented limitation*.

Actual numbers are produced on the Colab run and backfilled into the README — never guessed here.

---

## AI Tool Plan

- **Label stress-testing (done before annotation).** Ran 3 adversarial boundary-review passes that materially tightened all three label boundaries (see §3). Added fused "gold" examples (Kid A and DFA for argument; Charli sidechain as a reaction that *names a real technique but stays reaction*) and folded the reaction class into the hardest-edge-case decision rule (previously it only adjudicated argument vs opinion).
- **Annotation assistance — fully disclosed.** With scraping blocked (403), the corpus is **100% synthetic and disclosed as such** in the `source` column (`synthetic`). Posts were generated to exercise the taxonomy, including boundary cases, and **LLM-labeled / LLM-generated-with-label** against the locked rules, then validated/audited (`scripts/validate_dataset.py`, auditor: passed/no issues). Had scraping succeeded, the plan was to LLM **pre-label** scraped rows and human-review every one — that pre-labeling path is disclosed here for transparency even though no scraped rows exist.
- **Failure analysis (planned, post-Colab).** `scripts/error_analysis.py` pulls the wrong predictions; we will hand-analyze ≥3, with explicit attention to the argument↔opinion confusion cell, and write the findings into the README's analysis BACKFILL blocks.

---

## Hard Annotation Decisions

Three real calls made during annotation, and the rule that decided them:

1. **"Mac DeMarco is overrated, his songs all sound the same and the production is lazy."**
   *Decision: opinion (not argument).* It has two reason-clauses, so it *looks* argued — but "sound the same" is a blanket universal and "lazy" is a vague restatement; neither is a checkable referent. Delete-the-clause test: the verdict ("overrated") stands on its own confidence. A disagreeing fan can only say "no it isn't." → opinion.

2. **"the way Charli sidechains the whole mix to the kick on the second drop of 'Von dutch' live — I felt it in my chest, couldn't breathe, on repeat since."**
   *Decision: reaction (not argument).* It names a *real, falsifiable* technique (sidechain compression at a locatable instance), which would normally be argument-grade evidence — but the technique is offered as the **cause of a feeling**, not in support of a standing thesis. Necessary-but-not-sufficient rule + "disagree with the writer, or only with reality?" → reaction.

3. **"Kid A aged better than OK Computer specifically because of the production… buries the guitars, runs Thom's vocals through the ondes Martenot… 'The National Anthem' detuned bassline and free-jazz horn breakdown."**
   *Decision: argument.* A comparative verdict ("aged better") that survives the comparative subrule: the support is a *specific functional why* (named instruments, named track, a falsifiable production mechanism), not "more ambitious / does more." Delete the production clause and the verdict loses its support. A disagreeing fan could cite a counter-fact about the production. → argument.
