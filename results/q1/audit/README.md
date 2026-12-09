# Verified original allocation sweep

These are completed original experiments on the frozen legacy Qwen-MLP response bank, with immediate feedback. The nine conditions use 20 training pools for choosing settings and 30 evaluation pools per condition. They are separate from the later temporal-response and delayed-feedback follow-up campaign.

Regret is expected missed clicks. Values after ± are pointwise 95% Student-t interval half-widths across evaluation pools. Policy differences are paired within pools. These results are descriptive; no multiplicity-adjusted significance claim is attached to this sweep.

## Results

| Condition | Articles | Rounds | Fixed test | UCB | TS | Discounted TS |
|---|---:|---:|---:|---:|---:|---:|
| Stationary | 2 | 100,000 | 39 ± 29 | 10 ± 4 | 19 ± 9 | 21 ± 5 |
| Stationary | 5 | 100,000 | 104 ± 64 | 43 ± 12 | 66 ± 9 | 94 ± 11 |
| Stationary | 10 | 100,000 | 379 ± 121 | 66 ± 23 | 128 ± 12 | 187 ± 15 |
| Stationary | 20 | 100,000 | 739 ± 370 | 132 ± 84 | 265 ± 24 | 371 ± 18 |
| Stationary | 50 | 100,000 | 1,728 ± 785 | 138 ± 28 | 600 ± 27 | 871 ± 23 |
| Stationary | 10 | 1,000 | 29 ± 14 | 17 ± 4 | 28 ± 5 | 29 ± 5 |
| Stationary | 10 | 10,000 | 179 ± 56 | 47 ± 16 | 80 ± 6 | 80 ± 5 |
| Abrupt drift | 10 | 100,000 | 3,410 ± 1,404 | 629 ± 202 | 1,360 ± 367 | 770 ± 59 |
| Gradual drift | 10 | 100,000 | 1,601 ± 397 | 649 ± 270 | 642 ± 192 | 444 ± 67 |

Fixed test means a training-selected uniform exploration fraction followed by commitment to the empirical winner. It is distinct from the specialized two-arm Test & Roll formula and the later reward-oriented budget search. UCB, epsilon-greedy, and discounted TS use training-selected settings; standard TS uses Beta(1,1) priors.

At ten articles and 1,000 rounds, fixed-test-minus-TS regret is **+0.8 ± 12.2**, leaving the comparison unresolved. At fifty articles and 100,000 rounds it is **+1,128 ± 788**. Different article counts use different candidate pools and best-article rates, so higher absolute regret does not isolate a causal effect of article count.

![Paired fixed-test-minus-TS contrasts](../figures/paired_fixed_test_vs_ts.png)

[All 63 policy cells, selected variants, and paired differences](policies.csv) · [Validation checks and source hashes](validation.json) · [Original condition summaries](../summary.json)

The CSV also retains the power-sizing heuristic, epsilon-greedy, and uniform allocation. The stronger allocation follow-ups are under [final validation](../../final_validation_20261121/q1_allocation/).

## Reproduce

Run these commands from the repository root:

```bash
# Download the saved original arrays; no model weights are needed.
git lfs pull --include="results/q1/**"
# Reproduce training-only selections and the saved numerical results.
python -m scripts.final_validation.q1_broad_audit
# Replot the compact CSV without raw arrays or a GPU.
python -m scripts.final_validation.q1_broad_audit --plot-only
```

The full audit verifies cached environment shapes, probability bounds, horizons, 20/30 train/evaluation pool counts, selected variants, cumulative-regret integrity, all 63 regret intervals, and paired differences against TS. It records relative source paths and SHA-256 hashes. The plot-only mode uses the committed CSV and does not verify raw outputs. Neither command reruns model inference or policy experiments.
