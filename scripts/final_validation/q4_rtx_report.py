"""Audit the completed RTX agents and run explicitly exploratory CPU prior controls.

No model inference is performed. Pool-level vectors, response failures and all
conditions are retained. The prior-to-rate map is the pre-existing Q4 map.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

from scripts.final_validation.common import interval, write_json
from scripts.final_validation.q4_statistics import BASE_CTR, make_prior, simulate
from src.evaluation.bandit_metrics import metrics

ROOT = Path("results/llm_rtx_20261129")
OUT = ROOT / "detailed_analysis"
PROTOCOL = Path("experiments/llm_rtx_20261129/protocol.json")
LEGACY = Path("results/final_validation_20261121")
CONDITIONS = ("original", "temperature0", "shuffle", "anonymous", "warmup", "always_stats")
STRENGTHS = (10, 100, 1000)
SHUFFLES = 50
SEED = 20261204


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contrast(family, left, right, x, y):
    delta = np.asarray(x, float) - np.asarray(y, float)
    assert delta.shape == (30,) and np.isfinite(delta).all()
    value = interval(delta)
    p = float(stats.ttest_1samp(delta, 0).pvalue) if delta.std() else (1.0 if np.all(delta == 0) else 0.0)
    return {"family": family, "left": left, "right": right,
            "difference": value["mean"], "ci95_half": value["half_width_95"],
            "p_two_sided": p, "paired_runs": delta.tolist()}


def holm(rows):
    for family in {r["family"] for r in rows}:
        members = sorted([r for r in rows if r["family"] == family], key=lambda r: r["p_two_sided"])
        previous = 0.0
        for i, row in enumerate(members):
            previous = max(previous, min(1.0, (len(members) - i) * row["p_two_sided"]))
            row["p_holm"] = previous
            row["family_size"] = len(members)


def diagnostics(arrays, tag, mu, uniforms):
    choices = arrays[tag + "/choice"]
    failures = arrays[tag + "/parse_failed"].astype(bool)
    called = arrays[tag + "/tool_called"].astype(bool)
    tokens = arrays[tag + "/completion_tokens"]
    shows, clicks = np.zeros_like(mu, float), np.zeros_like(mu, float)
    matches = np.empty_like(choices, bool)
    for t in range(500):
        means = (1 + clicks) / (2 + shows)
        arm = choices[:, t]
        matches[:, t] = np.isclose(means[np.arange(30), arm], means.max(1), rtol=0, atol=1e-12)
        shows[np.arange(30), arm] += 1
        clicks[np.arange(30), arm] += arrays[tag + "/reward"][:, t]
    inst = mu.max(1)[:, None] - mu[np.arange(30)[:, None], choices]
    exposed = called & ~failures
    single_failed = failures & ~called
    return {
        "failures": int(failures.sum()), "tool_calls": int(called.sum()),
        "single_call_failures": int(single_failed.sum()),
        "single_call_failures_at_160_tokens": int((single_failed & (tokens == 160)).sum()),
        "single_call_failures_at_budget_fraction": float((tokens[single_failed] == 160).mean()) if single_failed.any() else None,
        "valid_exposed_decisions": int(exposed.sum()),
        "posterior_mean_agreement_valid_exposed": float(matches[exposed].mean()) if exposed.any() else None,
        "fraction_arms_tried": interval((shows > 0).mean(1)),
        "early_regret_100": interval(inst[:, :100].sum(1)),
        "late_regret_100": interval(inst[:, -100:].sum(1)),
        "curve_mean": inst.cumsum(1).mean(0).tolist(),
        "curve_ci95": (stats.t.ppf(.975, 29) * inst.cumsum(1).std(0, ddof=1) / np.sqrt(30)).tolist(),
        "agreement_note": "Descriptive decision-weighted agreement with any unrounded posterior-mean maximizer; only valid, statistics-exposed actions. Not a causal effect of tool use.",
        "budget_note": "Per-round token counts sum both calls when a tool is used. Only single-call failures can be matched directly to the 160-token cap. Finish reasons were not retained.",
    }


def main():
    protocol = json.loads(PROTOCOL.read_text())
    models = [s["model"].split("/")[-1] for s in protocol["models"]]
    source_hashes = {str(PROTOCOL): digest(PROTOCOL), str(Path(__file__)): digest(__file__)}
    for path, expected in protocol["environment_sha256"].items():
        assert digest(path) == expected, path
        source_hashes[path] = expected
    env = np.load("results/q4/envs.npz")
    baseline_path = LEGACY / "q4_statistics/summary.json"
    baseline = json.loads(baseline_path.read_text())
    assert baseline["provenance"]["inputs_sha256"]["results/q4/envs.npz"] == protocol["environment_sha256"]["results/q4/envs.npz"]
    source_hashes[str(baseline_path)] = digest(baseline_path)
    rows, vectors, originals, validations = [], {}, {}, 0
    for spec in protocol["models"]:
        model = spec["model"].split("/")[-1]
        for condition in CONDITIONS:
            folder = ROOT / "q4_ablation" / model / condition
            path = folder / "summary.json"
            data = json.loads(path.read_text())
            assert data["model_revision"] == spec["revision"]
            assert data["resumed_at_round"] == 0
            assert "RTX PRO 6000" in data["hardware"]["gpu"]
            assert data["hardware"]["slurm_account"] == "cse592f26_class"
            for source, expected in data["provenance"]["inputs_sha256"].items():
                local = source.split("/news-bandits-llm-rtx-20261129/", 1)[-1]
                assert digest(local) == expected, (path, source)
            source_hashes[str(path)] = digest(path)
            source_hashes[str(folder / "decisions.npz")] = digest(folder / "decisions.npz")
            count = sum(len(r["regret_runs"]) * 500 for r in data["results"])
            if condition == "original":
                originals[model] = data
            with np.load(folder / "decisions.npz") as arrays:
                for result in data["results"]:
                    tag = result["tag"]
                    k = int(tag.split("_")[0][1:])
                    mu = env[f"K{k}_mu"]
                    choice = arrays[tag + "/choice"]
                    assert choice.shape == (30, 500) and (choice >= 0).all() and (choice < k).all()
                    assert np.allclose(metrics(choice, mu)["regret_runs"], result["regret_runs"], rtol=0, atol=1e-5)
                    reward = env[f"K{k}_uniforms"][:, :500] < mu[np.arange(30)[:, None], choice]
                    assert np.array_equal(reward, arrays[tag + "/reward"].astype(bool))
                    assert arrays[tag + "/parse_failed"].mean() == result["parse_failure_rate"]
                    assert arrays[tag + "/tool_called"].mean() == result["tool_call_rate"]
                    vectors[model, condition, tag] = result["regret_runs"]
                    diag = diagnostics(arrays, tag, mu, env[f"K{k}_uniforms"])
                    rows.append({"model": model, "condition": condition, "tag": tag,
                                 "regret": result["regret"], "parse_failure_rate": result["parse_failure_rate"],
                                 "tool_call_rate": result["tool_call_rate"], "tokens_per_1k": result["tokens_per_1k"],
                                 "decision_seconds_per_1k": data["seconds_decisions"] / count * 1000,
                                 "diagnostics": diag})
                    validations += 1
            print("Audited", model, condition, flush=True)
    comparisons = []
    for (model, condition, tag), vector in vectors.items():
        key = f"{model}/{condition}/{tag}"
        K = tag.split("_")[0]
        if tag.endswith("_tool") and (model, condition, K + "_notool") in vectors:
            comparisons.append(contrast("optional_tool", key, f"{model}/{condition}/{K}_notool", vector, vectors[model, condition, K + "_notool"]))
        if condition != "original":
            comparisons.append(contrast("ablation", key, f"{model}/original/{tag}", vector, vectors[model, "original", tag]))
        comparisons.append(contrast("posterior_mean", key, K + "/posterior_mean", vector,
                                    baseline["results"][K]["policies"]["tool_mean"]["regret_runs"]))
    for m1, m2 in itertools.combinations(models, 2):
        for tag in ("K5_notool", "K5_tool", "K10_notool", "K10_tool"):
            comparisons.append(contrast("cross_model", f"{m1}/original/{tag}", f"{m2}/original/{tag}",
                                        vectors[m1, "original", tag], vectors[m2, "original", tag]))
    holm(comparisons)
    expected = {"optional_tool": 40, "ablation": 72, "posterior_mean": 88, "cross_model": 24}
    assert {family: sum(r["family"] == family for r in comparisons) for family in expected} == expected

    prior_plan = {"status": "Exploratory analysis after inspecting agent results; not preregistered",
                  "strengths": list(STRENGTHS), "shuffles": SHUFFLES, "seed": SEED,
                  "mapping": "Existing q4_statistics.make_prior: BASE_CTR * exp(linspace(1,-1,K)), normalized to mean BASE_CTR",
                  "baseline": "Same-strength flat prior and within-pool shuffled rank priors; invalid ranking becomes flat",
                  "unit": "30 pools; 50 shuffled controls averaged inside each pool"}
    write_json(OUT / "prior_analysis_plan.json", prior_plan)
    prior_rows, prior_contrasts, ranks = [], [], []
    for mi, model in enumerate(models):
        for k in (5, 10):
            mu, uniforms = env[f"K{k}_mu"], env[f"K{k}_uniforms"][:, :500]
            rankings = originals[model]["prior_rankings"][f"K{k}"]
            valid = np.array([r is not None for r in rankings])
            assert len(rankings) == 30
            hits = [int(r[0] == mu[i].argmax()) for i, r in enumerate(rankings) if r is not None]
            bound = stats.binomtest(sum(hits), len(hits), p=1/k).proportion_ci()
            ranks.append({"model": model, "K": k, "valid_rankings": int(valid.sum()), "top_hits": sum(hits),
                          "top_hit_rate": float(np.mean(hits)), "hit_exact_ci95": [bound.low, bound.high],
                          "chance_rate": 1/k, "missing_handling": "Invalid ranking retained as a flat prior in simulations"})
            rng = np.random.default_rng(SEED + 1000 * mi + k)
            shuffled = [[None if r is None else rng.permutation(r).tolist() for r in rankings] for _ in range(SHUFFLES)]
            for strength in STRENGTHS:
                seed = SEED + 10 * k
                ranked = metrics(simulate(mu, uniforms, "ts", seed, make_prior(rankings, k), strength), mu)["regret_runs"]
                flat = metrics(simulate(mu, uniforms, "ts", seed, np.full((30, k), BASE_CTR), strength), mu)["regret_runs"]
                controls = [metrics(simulate(mu, uniforms, "ts", seed, make_prior(order, k), strength), mu)["regret_runs"] for order in shuffled]
                random_mean = np.asarray(controls).mean(0)
                row = {"model": model, "K": k, "strength": strength,
                       "ranked": interval(ranked), "flat": interval(flat), "shuffled": interval(random_mean)}
                prior_rows.append(row)
                key = f"{model}/K{k}/strength{strength}"
                for name, ref in (("flat", flat), ("shuffled", random_mean)):
                    prior_contrasts.append(contrast("headline_prior", key, name, ranked, ref))
                print("Prior control", model, k, strength, flush=True)
    holm(prior_contrasts)
    assert len(prior_contrasts) == 48
    source_hashes["scripts/final_validation/q4_statistics.py"] = digest("scripts/final_validation/q4_statistics.py")
    summary = {"validation": {"conditions": 24, "configurations": validations,
                              "llm_decisions": validations * 15000,
                              "parse_failures": sum(r["diagnostics"]["failures"] for r in rows),
                              "all_rewards_and_regrets_reconstructed": True, "all_source_hashes_verified": True,
                              "all_pinned_revisions_verified": True, "all_actual_gpus_rtx": True,
                              "all_actual_accounts_class": True, "all_runs_uninterrupted": True},
               "conditions": rows, "contrasts": comparisons, "contrast_family_sizes": expected,
               "prior_plan": prior_plan, "headline_rankings": ranks, "prior_results": prior_rows,
               "prior_contrasts": prior_contrasts, "source_sha256": source_hashes,
               "inference": "Exploratory paired pointwise 95% Student-t intervals over 30 pools; Holm within complete listed families. One generation seed per condition; no claims of equivalence.",
               "failure_policy": "All fallback decisions remain in the primary regret estimand; valid-only regret is not reported because removing failed decisions changes trajectories and selection."}
    write_json(OUT / "summary.json", summary)
    for name, data in (("conditions", rows), ("contrasts", comparisons), ("headline_rankings", ranks), ("prior_contrasts", prior_contrasts)):
        flat = [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in data]
        with (OUT / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    print("Validated", summary["validation"], flush=True)
    for family in (*expected, "headline_prior"):
        members = [r for r in comparisons + prior_contrasts if r["family"] == family]
        print(family, "Holm-significant", sum(r["p_holm"] < .05 for r in members), "of", len(members), flush=True)


if __name__ == "__main__":
    main()
