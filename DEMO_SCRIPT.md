# TakeMeter — Demo Script (3–5 minutes)

Goal: show the classifier working live, narrate one correct and one incorrect prediction, then walk the evaluation report. Keep it tight.

**Setup before recording:** the model is already trained in `./model/`, so `python app.py` works live (Gradio in a browser tab). Have `README.md` (backfilled), `outputs/confusion_matrix.png`, and `outputs/calibration.png` open in tabs.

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
Use the model's single real miss (from `scripts/error_analysis.py` / `outputs/error_patterns.md`). Paste this short post into the app:
> *"obsessed obsessed obsessed cannot stop playing this."*

> "Here's the one post it got wrong — out of 54. This is really a **reaction**: pure affect, no rankable verdict, no named object. The model called it **opinion** — but look, at only **0.44 confidence**, it basically flagged its own uncertainty. The post is so short there are no structural cues — no technique, no comparison — just raw enthusiasm, and that emotional register overlaps with a strong opinion. It's a length-and-affect failure, the reaction↔opinion edge, not the argument boundary."

---

## Beat 5 — Walk the evaluation report (~75s)
Open `README.md` → *Full Evaluation Report*, plus `outputs/confusion_matrix.png` and `outputs/calibration.png`.
> "Headline metric is **macro-F1**, not accuracy — in the wild this corpus skews ~50/30/20, so accuracy would reward ignoring the rare **argument** class. The fine-tuned model gets **98.1%** (macro-F1 0.981) and the confusion matrix has a single off-diagonal cell — the reaction we just saw."
>
> "Now the honest headline: the **Groq zero-shot baseline scored a perfect 100%** — even on the 120 boundary cases I deliberately built to be confusable. So fine-tuning did **not** beat the baseline. That's not a model failure — it's the data. Synthetic posts stay *pragmatically* unambiguous to a 70B model no matter how lexically tricky they look; surface confusion isn't real difficulty. The only way to make this comparison meaningful is genuine scraped Reddit data — which is exactly why the writeup recommends the OAuth path. The calibration plot adds one more real finding: the model is *underconfident* — 98% accurate but only ~53% average confidence — so its scores aren't a trustworthy ranking signal here."

---

## Close (~20s)
> "So: a working three-way classifier, a fully real and leakage-free local pipeline, and — most importantly — an honest result. The baseline won on synthetic data, and the report explains exactly why and what would change it. That intellectual honesty *is* the project. That's TakeMeter."

---

**Checklist while recording:** [ ] 3–5 posts classified with visible confidence · [ ] one correct prediction explained · [ ] the one incorrect prediction explained · [ ] evaluation report shown: macro-F1 rationale + confusion matrix + the honest baseline result (baseline 100% vs fine-tune 98.1%) + calibration finding.

**Do NOT say** the model beat the baseline — it didn't, and the honesty is the point.
