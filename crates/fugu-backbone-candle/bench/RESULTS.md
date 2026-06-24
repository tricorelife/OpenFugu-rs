# Real-LLM routing experiments — honest results

Two reproducible experiments asking the central Fugu question — **does routing
beat the best single model?** — with REAL LLMs and ground-truth answers. No
result is engineered; the harnesses report whatever the data says.

## Pipeline
1. `dump-features` (Rust/candle): Qwen3-0.6B penultimate hidden state per question.
2. `scripts/route_experiment.py`: label each worker (API, checkpointed) → per-domain
   accuracy matrix → find the complementary subset → (if headroom) train a softmax
   **routing policy** (policy-gradient on PCA'd hidden → maximize expected reward)
   on a stratified train/test split → compare on held-out.
3. `bench-real` (Rust): the live coordinator path (candle router → real pool).

## Finding 1 — comparably-strong models: NO lift (expected)
12 easy + 30 hard ground-truth Qs (math / logic-traps / classical-Chinese),
workers {deepseek-chat, qwen-plus, glm-4-flash, qwen2.5-7b, gemini-flash}:

| worker | math | trick | zh | overall |
|---|---|---|---|---|
| deepseek-chat | 1.00 | 0.90 | 1.00 | **0.97** |
| qwen-plus | 1.00 | 0.90 | 1.00 | **0.97** |
| glm-4-flash | 0.30 | 0.50 | 1.00 | 0.60 |
| qwen2.5-7b | 0.00 | 0.20 | 0.90 | 0.37 |
| gemini-flash | 0.80 | 0.40 | 0.30 | 0.50 |

deepseek/qwen-plus **dominate every domain** → domain-oracle = best-single = 0.97,
**headroom +0.000**. With a dominant model present, orchestration cannot beat it —
you'd just use it. (Matches the media caveat: "orchestration doesn't win everywhere.")

## Finding 2 — apparent complementarity at small N was NOISE (corrected at N=60)
At **30 questions**, a weak pool looked complementary: gemini-flash math 0.80 /
zh 0.30 vs glm-4-flash math 0.30 / zh 1.00 → domain-oracle 0.767 vs best-single
0.600, an apparent **+16.7% headroom**. But the trained routing policy only **tied**
best-single on the 12-Q held-out — a red flag.

Re-running at **60 questions** (20/domain, more stable) shows the crossover was
mostly small-sample noise:

| worker | math | trick | zh | overall |
|---|---|---|---|---|
| glm-4-flash | 0.65 | 0.65 | 1.00 | **0.77** |
| qwen2.5-7b | 0.05 | 0.25 | 0.90 | 0.40 |
| gemini-flash | 0.60 | 0.35 | 0.15 | 0.37 |

glm-4-flash is now **best in every domain** (incl. math) → it **dominates**,
domain-oracle = best-single = 0.767, **headroom +0.000**. The N=30 "gemini wins
math" was variance, not a real specialism.

## Finding 3 — GPQA-Diamond (PhD-level science MC) via the local gateway: still NO lift
Took the original Fugu setting (a *hard* benchmark where vendors differ) to a 50-Q
GPQA-Diamond pilot, 4 frontier models through the local UserAgent gateway, auto-graded
on `\boxed{LETTER}`. Two measurement bugs had to be fixed first — and both, uncaught,
would have *manufactured a fake routing win*:

1. **`max_tokens=2048` truncated the reasoning before the boxed answer** → frontier
   models scored *below random* (gemini 0.14). Fix: `max_tokens=8000` + robust letter
   extraction (`\boxed`, "answer is", last-letter) + save raw responses for audit.
2. **gateway returned HTTP 500 on a fraction of calls** (gemini-3-flash: 50/50 — a
   provider/gateway fault, not accuracy; qwen/glm: transient). Counting a 500 as a
   wrong answer is dishonest. Fix: **retry** errored pairs (3 rounds), **drop** the
   fully-broken model, **complete-case** analysis (43/50 Qs all 3 models answered).

Clean result, 3 reliably-graded frontier models:

| worker | GPQA-Diamond (43 Qs) |
|---|---|
| qwen-3-7-max | **0.930** |
| deepseek-v4-flash | 0.698 |
| zhipu-glm-5-2 | 0.419 |

best-single = per-Q oracle = **0.930**, **headroom +0.000**: qwen-3-7-max is right on
*every* question any model gets right — it dominates this pilot, so a trained router
can only tie it. (Caveat: 0.93 is high for GPQA-Diamond — a 50-Q pilot subset, likely
easier/partly-seen than the full set; the *absolute* number isn't the claim. The
*relative* finding — one model dominates → no routing lift — is what's robust, and it
matches Findings 1–2.) Repro: `scripts/gpqa_experiment.py` then `scripts/gpqa_retry_clean.py`.

**Honest conclusion (robust across N=12/30/60, frontier+weak pools, AND GPQA-Diamond):** among the
models I can access on *verifiable short-answer* questions, **no genuine
complementarity emerges** — either frontier models all saturate, or one weaker
model dominates. So routing **ties** best-single; it does not beat it. The real,
honest win from routing is **avoiding the weak worker** (Finding 0 / `bench-real`:
+28 pts over random). We even took it to a **GPQA-Diamond** pilot (Finding 3, the
original Fugu *hard*-benchmark setting) and still found one model dominating →
+0.000 lift. A lift *over best-single* would require a pool where no single model
dominates the question distribution — plausibly on the *full* LiveCodeBench/GPQA sets
with a wider, genuinely-specialized vendor pool, which is benchmark-infra work, not
short verifiable trivia. We did NOT tune to manufacture a win — and twice killed
measurement bugs (truncation; gateway 500s) that would have *faked* one.

## Reproduce
```bash
# 1. hidden states for the question set
dump-features --model artifacts/qwen3-0.6b --questions <bench/questions*.json> --out <features.json>
# 2. label + measure + train (reads keys from ~/.useragent/.env, checkpoints labels)
python scripts/route_experiment.py <questions.json> <features.json> <labels.json> [pool-subset]
# 3. live coordinator over a real pool
FUGU_*_KEY=... bench-real --model artifacts/qwen3-0.6b --slot-models "..."
```
