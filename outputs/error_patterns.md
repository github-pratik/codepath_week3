# TakeMeter — Systematic Error Patterns

- Wrong predictions analyzed: **1**

## Biggest systematic failure mode

**`opinion` → `argument`** dominates: **1 / 1** errors (**100.0%** of all misses).

- Lexical fingerprint of this pair: `bounded_superlative` (1).
- Most of these misses are **short** posts.
- Likely root cause: the model over-credits any named musical referent (production, mix, bassline) as proof, promoting fig-leaf reasons to genuine arguments.

## Directional confusion (true → pred), ranked

| rank | true → pred | count | % of errors |
|---|---|---|---|
| 1 | `opinion` → `argument` | 1 | 100.0% |

## Which true label loses the most

| true label | errors | support | error rate |
|---|---|---|---|
| `argument` | 0 | 12.0 | 0.0% |
| `opinion` | 1 | 12.0 | 8.3% |
| `reaction` | 0 | 12.0 | 0.0% |

## Length skew

- short (≤ 15 words): **1** | medium (≤ 40): **0** | long (> 40): **0**
- **Errors skew toward SHORT posts** (100.0% of all misses are short). Short posts give the model little load-bearing signal, so it falls back on surface lexical cues — exactly where the argument/opinion/reaction boundary is thinnest.

## Keyword / sarcasm signals among errors

| signal family | misses containing it |
|---|---|
| `bounded_superlative` | 1 |

## Representative misses (top pairs)

### `opinion` → `argument`
- (conf n/a, 14w) "D'Angelo's Voodoo is the greatest R&B album of all time, full stop, no argument."

