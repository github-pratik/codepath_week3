# TakeMeter — Systematic Error Patterns

- Test examples: **54** | Wrong: **1** | Accuracy: **0.9815**
- Avg confidence WHEN WRONG: **0.436** | high-confidence (≥ 0.80) errors: **0**

## Biggest systematic failure mode

**`reaction` → `opinion`** dominates: **1 / 1** errors (**100.0%** of all misses).

- Lexical fingerprint of this pair: `raw_affect` (1).
- Most of these misses are **short** posts.
- Likely root cause: bare intensifiers ('so good', 'unreal') are being mistaken for bounded rankings, inventing a verdict where there is only affect.

## Directional confusion (true → pred), ranked

| rank | true → pred | count | % of errors |
|---|---|---|---|
| 1 | `reaction` → `opinion` | 1 | 100.0% |

## Which true label loses the most

| true label | errors | support | error rate |
|---|---|---|---|
| `argument` | 0 | 18 | 0.0% |
| `opinion` | 0 | 18 | 0.0% |
| `reaction` | 1 | 18 | 5.6% |

## Length skew

- short (≤ 15 words): **1** | medium (≤ 40): **0** | long (> 40): **0**
- **Errors skew toward SHORT posts** (100.0% of all misses are short). Short posts give the model little load-bearing signal, so it falls back on surface lexical cues — exactly where the argument/opinion/reaction boundary is thinnest.

## Keyword / sarcasm signals among errors

| signal family | misses containing it |
|---|---|
| `raw_affect` | 1 |

## Representative misses (top pairs)

### `reaction` → `opinion`
- (conf 0.436, 7w) "obsessed obsessed obsessed cannot stop playing this."

