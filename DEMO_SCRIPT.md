# TakeMeter — Demo Script (3–5 minutes)

Goal: show the classifier working live, narrate one correct and one incorrect prediction, then walk the evaluation report. Keep it tight.

**Setup before recording:** `python app.py` running (Gradio open in a browser tab), `README.md` already backfilled, `outputs/confusion_matrix.png` available.

---

## Beat 1 — What it is (~30s)
> "This is **TakeMeter**, a discourse-quality classifier for music talk on r/LetsTalkMusic and r/indieheads. It sorts any post into one of three labels — **argument**, **opinion**, or **reaction** — so a tool could surface real debate and de-prioritize drive-by takes. It's a fine-tuned DistilBERT, benchmarked against a Groq Llama-3.3-70B zero-shot baseline."

Show the Gradio app on screen.

---

## Beat 2 — Classify 3–5 posts live (~90s)
Paste each into the app and read the **predicted label + confidence** out loud. Suggested set (one per class, plus two boundary cases):

1. **(argument)** *"Kid A aged better than OK Computer specifically because of the production — it buries the guitars, runs Thom's vocals through the ondes Martenot, and lets the rhythm section drive on 'The National Anthem'. That's why it doesn't sound dated."*
2. **(opinion)** *"Tame Impala peaked with Lonerism and everything after is overrated. Fight me."*
3. **(reaction)** *"JUST got back from the Wednesday show and I am SHAKING. When they closed with 'Bull Believer' the whole room lost it. No thoughts left, just static."*
4. **(boundary — opinion)** *"Mac DeMarco is overrated, his songs all sound the same and the production is lazy."*
5. **(boundary — reaction)** *"the way Charli sidechains the mix to the kick on the second drop of 'Von dutch' live — I felt it in my chest, on repeat since."*

For each, point at the confidence bars: "high confidence here," or "notice it's less sure on this one."

---

## Beat 3 — Narrate one CORRECT prediction (~45s)
Use post #1 (argument).
> "It calls this **argument**, correctly. Why? There's a load-bearing, *checkable* reason — named instruments, a named track, a specific production mechanism. Delete that clause and the verdict 'aged better' loses its support. A fan who disagrees would have to cite a counter-fact, not just say 'no it isn't'. That's the line between argument and opinion, and the model learned it."

---

## Beat 4 — Narrate one INCORRECT prediction (~45s)
Use a real misclassification from `scripts/error_analysis.py` (most live in the argument↔opinion cell). If demoing live, use boundary post #4.
> "Here's where it struggles. This Mac DeMarco post is really **opinion** — 'sound the same' and 'lazy' are vague restatements, not checkable facts. But it *looks* argued because it has reason-clauses, so the model can over-call it **argument**. This is exactly the 'thin-justification' edge case we flagged in the taxonomy — and it's the same cell where human annotators disagree most."

---

## Beat 5 — Walk the evaluation report (~60s)
Open `README.md` → *Full Evaluation Report*, and `outputs/confusion_matrix.png`.
> "Headline metric is **macro-F1**, not accuracy — because in the wild this corpus skews ~50/30/20 opinion/reaction/argument, so accuracy would reward ignoring the rare **argument** class. We report a full per-class table; the non-negotiable gates are argument F1 ≥ 0.70 and argument recall ≥ 0.75. Here's the confusion matrix — note the argument↔opinion cell carries most of the error, which matches the boundary we just saw. And the fine-tuned model beats the Groq zero-shot baseline by at least +0.10 macro-F1, which was our acceptance gate against prompting alone."

---

## Close (~15s)
> "So: a working three-way discourse-quality classifier, an honest synthetic-data story because Reddit blocked scraping, and an evaluation built around the rare class that actually matters. That's TakeMeter."

---

**Checklist while recording:** [ ] 3–5 posts classified with visible confidence · [ ] one correct prediction explained · [ ] one incorrect prediction explained · [ ] macro-F1 rationale + confusion matrix + baseline comparison shown.
