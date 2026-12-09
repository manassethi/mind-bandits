# Experiment Results

Headline results from the final report. All results are **semi-synthetic**: a click model fitted to MIND-large generates rewards and defines the regret oracle. They describe behavior within that simulator, not live-user performance.

Unless noted, ± is a 95% Student-t half-width over **30 paired pools**. Regret is expected missed clicks (lower is better). Compare values only within a table: response banks, oracles, and horizons differ across questions. Full details, multiplicity-corrected contrasts, and reproduction steps are in the [README](README.md).

## Response model (temporal validation, November 15)

| Model | AUC | Group AUC | Log loss | ECE |
|---|---:|---:|---:|---:|
| Logistic | 0.666 | 0.631 | 0.1654 | 0.0102 |
| Bilinear | 0.673 | 0.640 | 0.1658 | 0.0119 |
| **MLP (primary)** | **0.705** | **0.665** | **0.1609** | **0.0075** |

[Full table](results/final_validation_20261121/tables/temporal_simulator.csv)

## Q1: A/B testing vs. bandits

K = 10, immediate feedback, temporally calibrated response models. Test–roll uses the training-selected test fraction.

| Model | T | Test–roll | UCB | TS |
|---|---:|---:|---:|---:|
| Logistic | 10k | 115 ± 25 | 43 ± 19 | 77 ± 7 |
| Bilinear | 10k | 136 ± 33 | 53 ± 20 | 82 ± 8 |
| MLP | 10k | 146 ± 46 | 43 ± 7 | 84 ± 5 |
| Logistic | 100k | 356 ± 123 | 63 ± 23 | 132 ± 13 |
| Bilinear | 100k | 311 ± 90 | 51 ± 11 | 129 ± 12 |
| MLP | 100k | 257 ± 64 | 87 ± 41 | 138 ± 13 |

With feedback batches of 1,000, UCB − TS regret is +22.1 ± 14.7 under the original tuning, but −12.5 ± 13.5 (unresolved) after training-only retuning for that batch size.

[All allocation conditions](results/final_validation_20261121/tables/q1_allocation.csv) · [Batch retuning](results/final_validation_20261121/q1_batch_retune/summary.json)

## Q2: Content features under article churn

20 live articles, 20,000 rounds, d = 32. SAE − control regret; positive values favor the control.

| Layer | vs. dense PCA | vs. wide random projection | Label AUROC: SAE / PCA / wide random |
|---|---:|---:|---:|
| Gemma 3 1B, L17 | +39.7 ± 36.3 | −87.6 ± 26.8 | 0.738 / 0.621 / 0.600 |
| Gemma 3 12B, L12 | +91.8 ± 31.3 | −57.1 ± 24.4 | 0.659 / 0.595 / 0.635 |
| Gemma 3 12B, L41 | +128.6 ± 31.9 | −25.9 ± 28.7 | 0.695 / 0.598 / 0.618 |

Dense PCA beats SAEs at both 12B layers after Holm correction. The 1B dense contrast and the L41 wide-random contrast are unresolved. Shuffled-SAE label AUROC stays near chance (0.486–0.513).

[All feature contrasts](results/final_validation_20261121/tables/q2_matched_contrasts.csv) · [Semantic results](results/final_validation_20261121/semantic_comparison/summary.json)

## Q3: Feature removal after retraining

Top-ranked minus equal-size random removal; positive values mean removing important coordinates hurts more.

| Layer | k | Qwen response model | BGE response model |
|---|---:|---:|---:|
| 12B, L41 | 4 | +64.2 ± 25.7 | +61.7 ± 21.2 |
| 12B, L41 | 8 | +139.5 ± 36.8 | +111.1 ± 29.1 |
| 12B, L41 | 16 | +135.9 ± 39.7 | +136.2 ± 41.4 |
| 12B, L12 | 16 | −83.5 ± 31.3 | −81.4 ± 29.2 |

[All removal contrasts](results/final_validation_20261121/tables/q3_necessity_contrasts.csv)

## Q4: LLM agents vs. direct numerical rules

500 decisions per pool, frozen legacy response bank, 390,000 agent decisions in total.

| Policy | K = 5 | K = 10 |
|---|---:|---:|
| Gemma-3-12B, no tool | 10.27 ± 4.87 | 11.49 ± 3.68 |
| Gemma-3-12B, optional tool | 7.47 ± 2.18 | 11.57 ± 3.07 |
| Qwen3-8B, no tool | 17.22 ± 4.40 | 17.99 ± 4.25 |
| Qwen3-8B, optional tool | 5.01 ± 0.89 | 11.98 ± 2.88 |
| Direct posterior mean | 5.28 ± 1.02 | 10.42 ± 2.04 |
| Thompson sampling | 9.12 ± 1.45 | 14.84 ± 2.59 |
| Empirical-Bayes TS | 7.48 ± 1.29 | 13.19 ± 1.98 |

The tool significantly helps Qwen, but no agent establishes an advantage over direct posterior-mean selection. A later study of newer models (Gemma 4, Qwen3.5, Qwen3.8), not included in the report, is in the [README](README.md#expanded-llm-study).

[All matched conditions](results/final_validation_20261121/tables/q4_matched_conditions.csv) · [All paired contrasts](results/final_validation_20261121/tables/q4_matched_contrasts.csv)
