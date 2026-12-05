# Completed newer-LLM results

All 24 model/condition combinations are complete: 88 agent configurations, 1,320,000 action rounds, and 38,490 retained parsing failures. Each configuration uses 30 paired pools, K=5 or K=10, and 500 rounds. Regret is expected missed clicks; lower is better. Values after ± are pointwise 95% Student-t interval half-widths over pools.

No optional-tool, ablation, original cross-model, or posterior-mean contrast survives its complete exploratory Holm family. Unresolved differences do not establish equivalence. All runs use one generation seed per condition and the original frozen response bank.

## Gemma-4-12B-IT

| Condition | K | No-tool regret | Statistics regret | Statistics exposure (%) | Statistics failures (%) |
|---|---:|---:|---:|---:|---:|
| original | 5 | 10.56 ± 4.38 | 6.56 ± 1.49 | 78.83 | 0.12 |
| original | 10 | 11.94 ± 3.90 | 11.63 ± 2.40 | 80.07 | 0.08 |
| temperature0 | 5 | 10.71 ± 4.89 | 6.68 ± 1.97 | 87.96 | 0.00 |
| temperature0 | 10 | 12.35 ± 3.59 | 11.51 ± 2.32 | 89.57 | 0.00 |
| shuffle | 5 | 9.14 ± 4.40 | 5.54 ± 1.54 | 76.13 | 0.14 |
| shuffle | 10 | 12.31 ± 4.44 | 11.82 ± 3.01 | 80.77 | 0.11 |
| anonymous | 5 | 8.39 ± 3.90 | 6.96 ± 1.71 | 64.35 | 0.07 |
| anonymous | 10 | 10.09 ± 3.56 | 10.96 ± 1.87 | 63.99 | 0.05 |
| warmup | 5 | 6.91 ± 3.64 | 5.66 ± 1.04 | 76.72 | 0.15 |
| warmup | 10 | 12.38 ± 4.54 | 10.52 ± 1.55 | 79.59 | 0.13 |
| always_stats | 5 | — | 6.26 ± 1.64 | 100.00 | 0.12 |
| always_stats | 10 | — | 11.17 ± 2.01 | 100.00 | 0.04 |

## Gemma-4-31B-IT

| Condition | K | No-tool regret | Statistics regret | Statistics exposure (%) | Statistics failures (%) |
|---|---:|---:|---:|---:|---:|
| original | 5 | 12.55 ± 5.14 | 12.18 ± 5.24 | 1.71 | 0.00 |
| original | 10 | 13.88 ± 4.35 | 10.97 ± 2.89 | 4.30 | 0.00 |
| temperature0 | 5 | 11.51 ± 5.14 | 11.08 ± 5.01 | 0.23 | 0.00 |
| temperature0 | 10 | 12.12 ± 4.24 | 11.03 ± 3.31 | 2.33 | 0.00 |
| shuffle | 5 | 11.45 ± 4.95 | 7.56 ± 2.87 | 1.08 | 0.00 |
| shuffle | 10 | 15.46 ± 4.45 | 11.20 ± 3.88 | 2.79 | 0.00 |
| anonymous | 5 | 9.79 ± 3.91 | 5.75 ± 2.49 | 2.40 | 0.00 |
| anonymous | 10 | 7.68 ± 3.27 | 10.70 ± 3.84 | 6.15 | 0.00 |
| warmup | 5 | 10.05 ± 5.20 | 11.24 ± 5.00 | 1.20 | 0.00 |
| warmup | 10 | 10.36 ± 4.17 | 11.09 ± 4.45 | 2.83 | 0.00 |
| always_stats | 5 | — | 5.76 ± 1.34 | 100.00 | 0.00 |
| always_stats | 10 | — | 12.15 ± 2.97 | 100.00 | 0.00 |

## Qwen3.5-9B

| Condition | K | No-tool regret | Statistics regret | Statistics exposure (%) | Statistics failures (%) |
|---|---:|---:|---:|---:|---:|
| original | 5 | 9.28 ± 3.26 | 7.36 ± 3.08 | 5.01 | 2.33 |
| original | 10 | 9.94 ± 3.28 | 12.35 ± 3.16 | 7.05 | 2.65 |
| temperature0 | 5 | 7.25 ± 3.99 | 9.11 ± 3.09 | 7.92 | 0.11 |
| temperature0 | 10 | 12.28 ± 3.95 | 12.89 ± 3.69 | 8.90 | 0.19 |
| shuffle | 5 | 8.82 ± 3.50 | 6.96 ± 2.87 | 4.92 | 2.13 |
| shuffle | 10 | 12.77 ± 4.32 | 9.52 ± 2.40 | 7.86 | 2.93 |
| anonymous | 5 | 8.77 ± 3.62 | 7.22 ± 1.83 | 6.81 | 2.26 |
| anonymous | 10 | 11.43 ± 3.65 | 11.74 ± 3.65 | 6.70 | 3.18 |
| warmup | 5 | 8.08 ± 4.02 | 5.52 ± 1.91 | 4.76 | 2.11 |
| warmup | 10 | 10.85 ± 4.06 | 13.32 ± 3.65 | 7.23 | 3.15 |
| always_stats | 5 | — | 5.98 ± 1.46 | 100.00 | 0.18 |
| always_stats | 10 | — | 12.02 ± 1.87 | 100.00 | 0.47 |

## Qwen3.8-27B

| Condition | K | No-tool regret | Statistics regret | Statistics exposure (%) | Statistics failures (%) |
|---|---:|---:|---:|---:|---:|
| original | 5 | 8.10 ± 3.57 | 6.71 ± 1.80 | 15.25 | 18.11 |
| original | 10 | 12.63 ± 3.90 | 9.41 ± 2.07 | 17.30 | 25.02 |
| temperature0 | 5 | 10.50 ± 4.55 | 6.19 ± 2.78 | 6.77 | 6.81 |
| temperature0 | 10 | 10.29 ± 4.22 | 9.92 ± 3.36 | 6.63 | 17.33 |
| shuffle | 5 | 7.96 ± 2.86 | 8.30 ± 2.65 | 15.87 | 19.20 |
| shuffle | 10 | 13.67 ± 4.06 | 9.94 ± 2.35 | 16.70 | 25.47 |
| anonymous | 5 | 8.23 ± 2.88 | 7.74 ± 1.66 | 16.23 | 26.11 |
| anonymous | 10 | 11.37 ± 3.84 | 11.88 ± 2.68 | 18.41 | 30.56 |
| warmup | 5 | 7.12 ± 3.66 | 8.25 ± 2.17 | 16.31 | 22.19 |
| warmup | 10 | 9.93 ± 3.95 | 10.88 ± 2.40 | 16.08 | 26.49 |
| always_stats | 5 | — | 7.05 ± 1.98 | 100.00 | 0.80 |
| always_stats | 10 | — | 9.62 ± 1.81 | 100.00 | 1.54 |

## Reading the diagnostics

In `always_stats`, statistics are supplied on every round; exposure is not a model-generated request. All other statistics variants offer an optional tool. Fallback actions remain in the primary regret metric and affect later histories. Qwen3.8 has substantial response-budget-related failures, so its results describe the executed LLM-plus-fallback policy.

The direct posterior-mean reference gives 5.28 ± 1.02 / 10.42 ± 2.04 at K=5/10. Primary mean-reference contrasts are paired within the same pools. All 88 posterior-mean contrasts, 40 tool contrasts, 72 ablations, and 24 original cross-model contrasts are in [the detailed summary](detailed_analysis/summary.json).

## Headline-prior controls

The existing rank-to-rate map uses the training CTR and fixed strengths 10, 100 and 1,000. Flat priors match base-rate knowledge and total strength; fifty within-pool shuffled rank assignments preserve the prior spread. Random controls are averaged within pools. Invalid rankings become flat priors. No one of the 48 comparisons survives Holm correction; these are exploratory checks, not a general negative result about language priors.

![All strengths against same-strength flat priors](figures/rtx_headline_priors.png)

[All prior contrasts](detailed_analysis/prior_contrasts.csv) · [Best-first counts](detailed_analysis/headline_rankings.csv) · [Reproduction instructions](../../experiments/llm_rtx_20261129/README.md)
