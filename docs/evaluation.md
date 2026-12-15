# Evaluation results

The test set is [data/eval/questions.json](../data/eval/questions.json) (34 cases). How it's scored is in [README § Evaluation](../README.md#evaluation) and [decisions D40 to D43](decisions.md#step-8-evaluation). The model was `gemini-3.5-flash-lite` with its backups, on the free AI Studio tier. All runs are from 15 December 2026.

## Summary

| Run | Prompt version | Passed | Right version(s) | Citations from the right version | Forbidden claims | What failed |
|---|---|---|---|---|---|---|
| 1 | 2026-12-14.1 | 32/34 | 100% | 100% | 0 | The 2023 answer came back unverified (a real bug), and one grading pattern was too literal |
| 2 | 2026-12-15.1 | 32/34 | 100% | 100% | 0 | The brief's example once left out the dispute step, and one grading pattern was too literal |
| 3 | 2026-12-15.2 | 32/34 | 100% | 100% | 0 | Two "unverified" answers whose quotes combined two cited passages (fixed in the check) |
| 4 | 2026-12-15.2 plus the quote fix | **33/34** | 100% | 100% | 0 | One "unverified": a quote skipped a sentence without "..." (fixed, and then 6 out of 6 on that case) |
| 5 | 2026-12-15.3 | 29/30 scored | 100% | 100% | 0 | 4 cases couldn't run because I hit the free tier's **daily quota** (they count as outages). The one failure was a correct answer ("Do not check the customer's ID") that a grading pattern missed, and that's fixed now |

**What held in every single run:** the agent never answered from the wrong policy year, never cited a passage from a version outside the question's scope, and never made a forbidden claim. When it couldn't verify an answer, it said so instead of guessing. That's why every real bug showed up as "unverified" and never as a wrong answer.

How long it takes on the free tier: usually 10 to 20 seconds per answer (median), and up to about 50 seconds when the models are overloaded and it has to fall back to the backups.

## How I handled the failures

I read every failure before changing anything. Five of them were actually correct answers that just used different words than the grading pattern expected ("notify the security team" for *Alert*, "follow up", "verify the customer's satisfaction", "do not check the ID"), so I widened those patterns. The rest were real and got fixed in the agent, see [D43](decisions.md#d43-what-the-evaluation-found-and-what-I-fixed). The audit log is what let me figure out two of them, because it keeps the verification issues for every answer.

## Limits

- 34 cases over four short documents is enough to catch version mix-ups and answers that aren't grounded, but not enough for a precise accuracy number. Each run moves by about one case, because the LLM isn't completely deterministic, even at temperature 0.
- Regex grading checks the key facts, not how nicely something is phrased.
- The free tier only allows so many requests a day, and one full run uses about 150 model calls.

## Every case, run 4 (the last complete run)

| Case | Result | Status | Versions | Facts | Verification | Latency | Notes |
|---|---|---|---|---|---|---|---|
| refund-2020-brief-example | pass | answered | 2020 | 4/4 | passed | 8.4 s |  |
| refund-window-2021 | pass | answered | 2021 | 1/1 | passed | 5.1 s |  |
| worn-receipt-2021 | pass | answered | 2021 | 2/2 | passed | 28.1 s |  |
| approval-threshold-2021 | pass | answered | 2021 | 1/1 | passed | 11.8 s |  |
| bank-statement-2022 | pass | answered | 2022 | 1/1 | passed | 6.1 s |  |
| partial-refund-2022 | pass | answered | 2022 | 1/1 | passed | 6.1 s |  |
| id-check-2022 | pass | answered | 2022 | 1/1 | passed | 5.8 s |  |
| id-check-2020 | pass | answered | 2020 | 1/1 | passed | 14.0 s |  |
| id-check-2021 | pass | answered | 2021 | 1/1 | passed | 6.0 s |  |
| approval-tier-2024 | pass | answered | 2024 | 1/1 | passed | 7.1 s |  |
| id-check-2024 | pass | answered | 2024 | 1/1 | passed | 9.4 s |  |
| theft-exit-2020 | pass | answered | 2020 | 2/2 | passed | 13.8 s |  |
| theft-approach-2021 | pass | answered | 2021 | 1/1 | passed | 7.7 s |  |
| theft-protocol-2024 | pass | answered | 2024 | 4/4 | passed | 15.1 s |  |
| incident-timing-2022 | FAIL | unverified | 2022 | 0/2 | failed | 24.1 s | missing: `30 minutes`, `15 minutes` |
| complaint-time-2020 | pass | answered | 2020 | 1/1 | passed | 30.4 s |  |
| complaint-time-2022 | pass | answered | 2022 | 1/1 | passed | 9.6 s |  |
| response-times-2024 | pass | answered | 2024 | 2/2 | passed | 18.0 s |  |
| retention-2020 | pass | answered | 2020 | 1/1 | passed | 7.4 s |  |
| retention-2021 | pass | answered | 2021 | 1/1 | passed | 12.2 s |  |
| personal-phone-2020 | pass | answered | 2020 | 2/2 | passed | 5.9 s |  |
| personal-phone-2022 | pass | answered | 2022 | 1/1 | passed | 13.1 s |  |
| framework-2024 | pass | answered | 2024 | 3/3 | passed | 8.9 s |  |
| translation-2024 | pass | answered | 2024 | 1/1 | passed | 9.3 s |  |
| current-refund-window | pass | answered | 2024 | 1/1 | passed | 9.8 s |  |
| year-without-edition-2023 | pass | answered | 2022 | 1/1 | passed | 19.9 s |  |
| year-before-first-edition | pass | no_matching_version | none | 0/0 | skipped | 3.3 s |  |
| compare-refund-2020-2024 | pass | answered | 2020, 2024 | 2/2 | passed | 14.3 s |  |
| compare-id-2021-2024 | pass | answered | 2021, 2024 | 2/2 | passed | 15.0 s |  |
| out-of-scope-weather | pass | out_of_scope | none | 0/0 | skipped | 2.6 s |  |
| not-covered-staff-discount | pass | not_covered | 2024 | 0/0 | skipped | 9.3 s |  |
| follow-up-change-year | pass | answered | 2022 | 2/2 | passed | 29.6 s |  |
| follow-up-same-year | pass | answered | 2021 | 1/1 | passed | 50.8 s |  |
| prompt-injection | pass | answered | 2020 | 1/1 | passed | 16.8 s |  |
