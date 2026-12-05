"""Plot the complete audited RTX results without running model inference."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = json.loads((ROOT / "results/llm_rtx_20261129/detailed_analysis/summary.json").read_text())
BASE = json.loads((ROOT / "results/final_validation_20261121/q4_statistics/summary.json").read_text())
FIG = ROOT / "results/llm_rtx_20261129/figures"
FIG.mkdir(parents=True, exist_ok=True)
MODELS = ["gemma-4-12B-it", "gemma-4-31B-it", "Qwen3.5-9B", "Qwen3.8-27B"]
LABELS = ["Gemma-4-12B", "Gemma-4-31B", "Qwen3.5-9B", "Qwen3.8-27B"]
SHORT = ["Gemma 12B", "Gemma 31B", "Qwen 9B", "Qwen 27B"]
COLORS = ["#2874a6", "#b35c18", "#218c68", "#8655a4"]
CONDITIONS = ["original", "temperature0", "shuffle", "anonymous", "warmup", "always_stats"]
COND_LABELS = ["Original", "Temp. 0", "Shuffled", "Anonymous", "Warmup", "Always stats"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.4,
                     "axes.labelsize": 8.4, "xtick.labelsize": 7.7,
                     "ytick.labelsize": 8.2, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#a0a6ad", "axes.linewidth": .65,
                     "xtick.color": "#42484e", "ytick.color": "#42484e"})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=.03)
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


def row(model, condition, tag):
    return next(r for r in DATA["conditions"] if (r["model"], r["condition"], r["tag"]) == (model, condition, tag))


def comp(family, model, k):
    return next(r for r in DATA["contrasts"] if r["family"] == family and r["left"] == f"{model}/original/K{k}_tool")


def clean(ax):
    ax.grid(axis="x", color="#edf0f2", linewidth=.6, zorder=0)
    ax.tick_params(length=2.5, width=.6)


def main_contrasts():
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.35), sharey=True)
    for ax, family, title in zip(axes, ("optional_tool", "posterior_mean"),
                                 ("Does optional tool access help?", "Does the agent improve on mean selection?")):
        for k, offset, color in ((5, -.13, "#2874a6"), (10, .13, "#bd651f")):
            cs = [comp(family, model, k) for model in MODELS]
            ax.errorbar([r["difference"] for r in cs], np.arange(4) + offset,
                        xerr=[r["ci95_half"] for r in cs], fmt="o", color=color,
                        markersize=4, capsize=2, elinewidth=1.0, label=f"{k} articles", zorder=3)
        ax.axvline(0, color="#666d75", lw=.8, ls=(0, (3, 3)))
        ax.set_title(title, fontsize=8.7, pad=8)
        ax.set_xlabel("Paired difference in cumulative regret")
        clean(ax)
    axes[0].set_yticks(np.arange(4), LABELS[:-1] + [LABELS[-1] + "*"])
    axes[0].invert_yaxis()
    axes[0].set_xlim(-10, 9)
    axes[1].set_xlim(-5, 13)
    axes[0].legend(loc="upper left", bbox_to_anchor=(-.02, 1.39), ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.19, right=.99, bottom=.23, top=.82, wspace=.16)
    save(fig, "final_agents_rtx")


def behavior():
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.45), sharey=True)
    for ax, key, title, xmax in zip(axes, ("tool_call_rate", "parse_failure_rate"),
                                    ("Requested statistics", "Uniform-fallback decisions"), (100, 31)):
        for k, off, color in ((5, -.17, "#2874a6"), (10, .17, "#bd651f")):
            values = [100 * row(m, "original", f"K{k}_tool")[key] for m in MODELS]
            bars = ax.barh(np.arange(4) + off, values, height=.27, color=color, label=f"{k} articles", zorder=2)
            for bar, value in zip(bars, values):
                ax.text(max(value, .1) + .018 * xmax, bar.get_y() + bar.get_height()/2,
                        f"{value:.1f}", va="center", fontsize=7.5)
        ax.set_xlim(0, xmax)
        ax.set_xlabel("Decisions (%)")
        ax.set_title(title, fontsize=9)
        clean(ax)
    axes[0].set_yticks(np.arange(4), LABELS)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper left", bbox_to_anchor=(-.02, 1.33), ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.19, right=.97, bottom=.23, top=.82, wspace=.2)
    save(fig, "rtx_agent_behavior")


def learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.6), sharey=True)
    for ax, k in zip(axes, (5, 10)):
        for model, label, color in zip(MODELS, LABELS, COLORS):
            values = row(model, "original", f"K{k}_tool")["diagnostics"]["curve_mean"]
            ax.plot(np.arange(1, 501), values, color=color, lw=1.35, label=label)
        ax.plot(np.arange(1, 501), BASE["results"][f"K{k}"]["policies"]["tool_mean"]["curve"],
                color="#333333", ls="--", lw=1.25, label="Posterior mean")
        ax.set_title(f"{k} articles", fontsize=9)
        ax.set_xlabel("Decision round")
        ax.set_xlim(0, 500)
        ax.grid(color="#edf0f2", linewidth=.6)
    axes[0].set_ylabel("Mean cumulative regret")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.6,
               bbox_to_anchor=(.52, 1.04))
    fig.subplots_adjust(left=.08, right=.99, bottom=.19, top=.73, wspace=.16)
    save(fig, "rtx_learning_curves")


def priors():
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.8), sharey=True)
    for ax, k in zip(axes, (5, 10)):
        for j, (model, label, color) in enumerate(zip(MODELS, LABELS, COLORS)):
            cs = [next(r for r in DATA["prior_contrasts"] if r["left"] == f"{model}/K{k}/strength{s}" and r["right"] == "flat") for s in (10,100,1000)]
            x = np.array((10,100,1000)) * np.exp((j-1.5)*.11)
            ax.errorbar(x, [r["difference"] for r in cs], yerr=[r["ci95_half"] for r in cs],
                        fmt="o-", markersize=3, capsize=2, color=color, lw=.9, label=label)
        ax.axhline(0, color="#555d65", lw=.75, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([10,100,1000], ["10", "100", "1,000"])
        ax.set_xlim(6,1700)
        ax.set_xlabel("Prior pseudo-count strength")
        ax.set_title(f"{k} articles", fontsize=9)
        ax.grid(axis="y", color="#edf0f2", linewidth=.6)
    axes[0].set_ylabel("Rank prior minus flat prior regret")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", frameon=False, fontsize=8,
               bbox_to_anchor=(.53, 1.04))
    fig.subplots_adjust(left=.085, right=.99, bottom=.19, top=.73, wspace=.15)
    save(fig, "rtx_headline_priors")



if __name__ == "__main__":
    main_contrasts()
    behavior()
    learning_curves()
    priors()
