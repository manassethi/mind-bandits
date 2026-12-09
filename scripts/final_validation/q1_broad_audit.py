"""Audit the completed original Q1 sweep and export portable numerical results.

Run from the repository root:
    python -m scripts.final_validation.q1_broad_audit
    python -m scripts.final_validation.q1_broad_audit --plot-only

The full audit uses existing arrays; it never trains a model or reruns a policy.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/q1"
OUT = BASE / "audit"
FAMILIES = {
    "A/B test (tuned length)": "ab_frac_",
    "A/B test (power analysis)": "ab_power_",
    "ε-greedy": "egreedy_",
    "UCB1": "ucb1_",
    "Thompson sampling": "thompson",
    "Discounted Thompson": "dthompson_",
}


def interval(values):
    return [float(np.mean(values)), float(stats.t.ppf(.975, len(values)-1)
            * np.std(values, ddof=1) / np.sqrt(len(values)))]


def require_array(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Download the Q1 arrays with git lfs pull --include='results/q1/**'.")
    with path.open("rb") as handle:
        if handle.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise RuntimeError(f"{path} is a Git LFS pointer. Run git lfs pull --include='results/q1/**', or use --plot-only.")


def audit():
    summary = json.loads((BASE / "summary.json").read_text())
    tuned = json.loads((BASE / "tuned.json").read_text())
    expected = {"K2", "K5", "K10", "K20", "K50", "K10_T1k", "K10_T10k", "K10_abrupt", "K10_gradual"}
    assert set(summary) == expected
    sources = [BASE / "summary.json", BASE / "tuned.json", Path(__file__).resolve(),
               *[ROOT / name for name in ("scripts/run_q1.py", "scripts/analyze_q1.py",
                 "src/bandits/runner.py", "src/bandits/environment.py", "src/bandits/policies.py")]]
    rows = []
    for condition, cell in summary.items():
        paths = {split: BASE / split / f"{condition}.npz" for split in ("train", "test")}
        environment = BASE / "envs" / f"test_{condition}.npz"
        for path in [*paths.values(), environment]:
            require_array(path)
            sources.append(path)
        with np.load(environment) as env:
            assert env["P"].shape == (30, 2000, cell["K"])
            assert int(env["horizon"]) == cell["T"] and str(env["drift"]) == cell["drift"]
            assert np.isfinite(env["P"]).all() and ((env["P"] >= 0) & (env["P"] <= 1)).all()
        with np.load(paths["train"]) as train, np.load(paths["test"]) as test:
            ts = test["thompson/regret"][:, -1]
            assert ts.shape == (30,)
            for family, prefix in FAMILIES.items():
                names = [key.split("/")[0] for key in train.files
                         if key.endswith("/regret") and key.split("/")[0].startswith(prefix)]
                selected = min(names, key=lambda name: train[name + "/regret"][:, -1].mean())
                saved = cell["families"][family]
                assert selected == saved["variant"] == tuned[condition][family], (condition, family)
                assert train[selected + "/regret"].shape[0] == 20
                reg = test[selected + "/regret"]
                assert reg.shape[0] == 30 and np.isfinite(reg).all()
                assert np.all(np.diff(reg, axis=1) >= -1e-8)
                assert test[selected + "/marks"][-1] == cell["T"]
                mean, half = interval(reg[:, -1])
                diff, diff_half = interval(reg[:, -1] - ts)
                np.testing.assert_allclose([mean, half], saved["regret"], rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose([diff, diff_half], saved["regret_minus_thompson"], rtol=1e-10, atol=1e-10)
                rows.append(dict(condition=condition, K=cell["K"], T=cell["T"], drift=cell["drift"],
                                 policy=family, selected_variant=selected, train_pools=20, test_pools=30,
                                 regret=mean, ci95=half, minus_ts=diff, minus_ts_ci95=diff_half))
            reg = test["uniform/regret"][:, -1]
            np.testing.assert_allclose(interval(reg), cell["uniform"]["regret"], rtol=1e-10, atol=1e-10)
            rows.append(dict(condition=condition, K=cell["K"], T=cell["T"], drift=cell["drift"],
                             policy="Uniform", selected_variant="uniform", train_pools=20, test_pools=30,
                             regret=interval(reg)[0], ci95=interval(reg)[1],
                             minus_ts=interval(reg-ts)[0], minus_ts_ci95=interval(reg-ts)[1]))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "policies.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    validation = {"response_bank": "Original legacy Qwen MLP; no temporal refit or new policy runs",
                  "conditions": len(summary), "selected_policy_cells": len(rows),
                  "train_pools_per_condition": 20, "evaluation_pools_per_condition": 30,
                  "checks": {"training_only_selection_reproduced": True, "saved_selection_matches_tuned_json": True,
                             "environment_shapes_horizons_probability_bounds": True,
                             "all_summary_intervals_reconstructed": True, "all_paired_ts_intervals_reconstructed": True},
                  "intervals": "Pointwise 95% Student-t intervals over pools; descriptive, no adjusted significance claims",
                  "sources_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps({k: validation[k] for k in ("conditions", "selected_policy_cells", "checks")}, indent=2))
    return rows


def plot(rows):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    conditions = [f"K{k}" for k in (2, 5, 10, 20, 50)] + ["K10_T1k", "K10_T10k", "K10_abrupt", "K10_gradual"]
    labels = [f"{k} articles, 100k rounds" for k in (2, 5, 10, 20, 50)] + ["10 articles, 1k rounds", "10 articles, 10k rounds", "10 articles, abrupt drift", "10 articles, gradual drift"]
    for y, condition in enumerate(conditions):
        row = next(r for r in rows if r["condition"] == condition and r["policy"] == "A/B test (tuned length)")
        ax.errorbar(float(row["minus_ts"]), y, xerr=float(row["minus_ts_ci95"]), fmt="o", ms=4,
                    color="#265d87" if y < 5 else "#b06139", capsize=3, lw=1)
    ax.axvline(0, color="#666666", ls="--", lw=.8)
    ax.set_yticks(range(9), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Fixed-test minus TS regret (expected missed clicks)")
    ax.set_title("Original allocation sweep\nPaired differences with pointwise 95% intervals")
    ax.grid(axis="x", alpha=.15)
    directory = BASE / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / "paired_fixed_test_vs_ts.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Plot committed policies.csv without downloading raw arrays")
    args = parser.parse_args()
    if args.plot_only:
        with (OUT / "policies.csv").open() as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = audit()
    plot(rows)


if __name__ == "__main__":
    main()
