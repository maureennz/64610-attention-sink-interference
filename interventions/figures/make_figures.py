"""Figures for the final results (poster and paper), drawn at poster size in matplotlib.

    python3 interventions/figures/make_figures.py [--out DIR]
Writes <name>.png (600 dpi) and <name>.pdf (vector) to interventions/figures/ (or DIR).
Data: interventions/results/final_exp2_agg.json (final Exp 2 runs) and the numbers below, copied from
interventions/results/final_exp2_{positive_control,seed1,n16}.txt and heads/results/<model>/exp1/head_set.csv.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE
D = json.loads((HERE.parent / "results" / "final_exp2_agg.json").read_text())
MODELS = [("qwen2.5-1.5b", "Qwen2.5-1.5B"), ("llama-3.2-1b", "Llama-3.2-1B")]
W = 10.2  # printed width (in) of a full-column figure

# poster palette, built around the header maroon (#962C37)
SINK, TARGET, DISTR, GRAY = "#962C37", "#00827A", "#B8791C", "#A9A39B"
SLATE, LIGHT = "#46576A", "#d8d4ce"
LOW, LEX, NOD = TARGET, DISTR, "#5f5a54"

plt.rcParams.update({  # matplotlib defaults, only enlarged for print
    "font.size": 18, "axes.titlesize": 20, "axes.labelsize": 18, "xtick.labelsize": 16, "ytick.labelsize": 16,
    "legend.fontsize": 16, "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ---- Exp 1: change in attention, similar − twin (final head sets; heads/results/<model>/exp1) ----
EXP1 = {"qwen2.5-1.5b": {"lex": [-0.185, 0.161, -0.011], "sem": [-0.032, 0.044, -0.005]},
        "llama-3.2-1b": {"lex": [-0.235, 0.219, 0.008], "sem": [-0.016, 0.021, -0.005]}}


def fig_attention():
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.9), sharey=True)
    cats, cols = ["target", "distractors", "sink"], [TARGET, DISTR, SINK]
    y = np.arange(3)
    for ax, (m, name) in zip(axes, MODELS):
        lex, sem = EXP1[m]["lex"], EXP1[m]["sem"]
        ax.barh(y - 0.2, lex, 0.38, color=cols, label="lexical")
        ax.barh(y + 0.2, sem, 0.38, color=cols, alpha=0.4, label="semantic")
        ax.axvline(0, color="black", lw=1.2)
        ax.set_xlim(-0.36, 0.34)
        ax.set_title(name)
        ax.set_yticks(y, cats)
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.set_xlabel("similar − twin")
    from matplotlib.patches import Patch
    fig.legend([Patch(color=SLATE), Patch(color=SLATE, alpha=0.4)], ["lexical", "semantic"],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig_r1_attention")


# ---- Exp 2 sweep ----
DELTAS = [-math.inf, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 6]
DLAB = ["−∞", "−4", "−2", "−1", "−.5", "0", ".5", "1", "2", "4", "6"]


def sweep(m, cond):
    rows = {r["delta"]: r for r in D[m]["sweep"] if r["family"] == "lex" and r["condition"] == cond}
    return [rows[d] for d in DELTAS]


def fig_sweep():
    fig, axes = plt.subplots(2, 2, figsize=(W, 7.6), sharex=True)
    x = np.arange(len(DELTAS))
    conds = [("low", "low-similarity twin", LOW, "-"), ("lex", "lexical", LEX, "-"), ("nodist", "no distractors", NOD, "--")]
    for j, (m, name) in enumerate(MODELS):
        for c, lab, col, ls in conds:
            rs = sweep(m, c)
            axes[0, j].plot(x, [r["dm"] for r in rs], ls, color=col, marker="o", ms=5, lw=2.4, label=lab)
            axes[0, j].fill_between(x, [r["lo"] for r in rs], [r["hi"] for r in rs], color=col, alpha=0.15, lw=0)
            axes[1, j].plot(x, [100 * r["acc"] for r in rs], ls, color=col, marker="o", ms=5, lw=2.4)
        axes[0, j].set_title(name)
        axes[0, j].set_ylim(-5.2, 0.8)
        axes[1, j].set_ylim(30, 104)
        for ax in axes[:, j]:
            ax.axvline(5, color="#999", lw=1, ls=":")
            ax.grid(axis="y", alpha=0.3)
        axes[1, j].set_xticks(x, DLAB, fontsize=13)

    axes[0, 0].set_ylabel("change in margin")
    axes[1, 0].set_ylabel("accuracy (%)")
    for ax in axes[:, 1]:
        ax.tick_params(labelleft=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    for ax in axes[1]:
        ax.set_xlabel("δ added to the sink score")
    fig.tight_layout()
    save(fig, "fig_r2_sweep")


# ---- Controls at δ = +2 ----
def fig_controls(delta=2.0):
    rows = [("none", "sink (retrieval heads)"), ("output_scale", "scale head output"),
            ("nonsink", "non-sink filler token"), ("nonsink_punct", "punctuation token"), ("random", "20 random head sets")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.9), sharey=True)
    y = np.arange(len(rows))
    for ax, (m, name) in zip(axes, MODELS):
        vals, err = [], [[], []]
        for key, _ in rows:
            if key == "random":
                rr = [(r["d_high"] + r["d_low"]) / 2 for r in D[m]["random"] if r["family"] == "lex" and r["delta"] == delta]
                v = float(np.mean(rr)); err[0].append(v - min(rr)); err[1].append(max(rr) - v)
            else:
                r = next(r for r in D[m]["controls"] if r["family"] == "lex" and r["delta"] == delta and r["control"] == key)
                v = (r["d_high"] + r["d_low"]) / 2; err[0].append(0); err[1].append(0)
            vals.append(v)
        colors = [SINK, SLATE, GRAY, GRAY, GRAY]
        ax.barh(y, vals, 0.6, color=colors)
        ax.errorbar(vals[-1], y[-1], xerr=[[err[0][-1]], [err[1][-1]]], fmt="none", ecolor="black", lw=1.5, capsize=5)
        ax.axvline(0, color="black", lw=1.2)
        ax.set_xlim(-1.0, 0.35)
        ax.set_title(name)
        ax.set_yticks(y, [r[1] for r in rows])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.3)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.set_xlabel("change in margin at δ = +2")
    fig.tight_layout()
    save(fig, "fig_r3_controls")


# ---- Positive control: lexical accuracy at δ = −∞ ----
R4 = {"qwen2.5-1.5b": (73.0, 72.0, 97.5), "llama-3.2-1b": (75.5, 75.0, 95.0)}


def fig_positive():
    fig, axes = plt.subplots(1, 2, figsize=(W, 4.0), sharey=True)
    labs, cols = ["unmodified", "sink\nremoved", "distractor attn.\nremoved"], [GRAY, SINK, TARGET]
    for ax, (m, name) in zip(axes, MODELS):
        v = R4[m]
        bars = ax.bar(range(3), v, 0.62, color=cols)
        ax.bar_label(bars, labels=[f"{x:g}%" for x in v], padding=3, fontsize=18)
        ax.set_ylim(0, 112)
        ax.set_xticks(range(3), labs, fontsize=16)
        ax.set_title(name)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("lexical accuracy (%)")
    fig.tight_layout()
    save(fig, "fig_r4_positive")


# ---- Replication: lexical accuracy across prompt sets ----
R5 = [("Qwen, original", 73.0, 72.0, 97.5), ("Qwen, new seed", 68.7, 69.7, 96.0), ("Qwen, 16 records", 63.0, 63.5, 89.5),
      ("Llama, original", 75.5, 75.0, 95.0), ("Llama, new seed", 77.0, 74.3, 95.3), ("Llama, 16 records", 67.5, 64.0, 95.0)]


def fig_replication():
    fig, ax = plt.subplots(figsize=(W, 3.8))
    y = np.arange(len(R5))
    for yi, (lab, a, b, c) in zip(y, R5):
        ax.plot([min(a, b, c), max(a, b, c)], [yi, yi], color=LIGHT, lw=2, zorder=1)
    ax.scatter([r[1] for r in R5], y, s=150, color=GRAY, zorder=3, label="unmodified")
    ax.scatter([r[2] for r in R5], y, s=150, color=SINK, zorder=4, marker="D", label="sink removed")
    ax.scatter([r[3] for r in R5], y, s=150, color=TARGET, zorder=3, label="distractor attention removed")
    ax.axhline(2.5, color="#bbb", lw=1)
    ax.set_yticks(y, [r[0] for r in R5])
    ax.set_ylim(5.6, -0.6)
    ax.set_xlim(58, 101)
    ax.set_xlabel("lexical accuracy (%)")
    ax.grid(axis="x", alpha=0.3)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.42, 1.28), fontsize=16, handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fig_r5_replication")


# ---- Methods: what δ does to one head's attention (illustrative p = 0.10) ----
def fig_sink_bars():
    p0, rest = 0.10, [("target", 0.40, TARGET), ("distractors", 0.30, DISTR), ("other", 0.20, LIGHT)]
    rows = [("δ = −∞", -math.inf), ("δ = −2", -2), ("δ = 0", 0), ("δ = +2", 2)]
    fig, ax = plt.subplots(figsize=(W * 0.92, 3.0))
    for i, (lab, d) in enumerate(rows):
        e = 0 if d == -math.inf else math.exp(d)
        z = 1 - p0 + p0 * e
        parts = [("sink", p0 * e / z, SINK)] + [(n, v / z, c) for n, v, c in rest]
        left = 0
        for n, v, c in parts:
            ax.barh(i, v, 0.7, left=left, color=c, label=n if i == 0 else None)
            if v > 0.07:
                ax.text(left + v / 2, i, f"{v:.2f}", ha="center", va="center", fontsize=16,
                        color="white" if c in (SINK, TARGET) else "black")
            left += v
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.22), fontsize=16)
    fig.tight_layout()
    save(fig, "fig_sink_bars")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE))
    OUT = Path(ap.parse_args().out)
    OUT.mkdir(parents=True, exist_ok=True)
    fig_attention(); fig_sweep(); fig_controls(); fig_positive(); fig_replication(); fig_sink_bars()
