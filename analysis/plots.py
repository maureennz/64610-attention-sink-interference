"""Paper figures from results/head_stats/ppl parquet files.

Usage: python analysis/plots.py --data analysis/fake --out analysis/figs --placeholder
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import stats  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8f8e88"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
COND_STYLE = {"low": (BLUE, "o"), "high": (ORANGE, "s"), "nodist": (AQUA, "^")}
CONFIG_STYLE = {("retrieval", "none"): (BLUE, "o", "retrieval heads"),
                ("retrieval", "nonsink"): (ORANGE, "s", "non-sink token"),
                ("retrieval", "output_scale"): (AQUA, "^", "output scaling")}
INF_GAP = 1.5

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.5, "lines.markersize": 5, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.constrained_layout.use": True,
})


def x_of(deltas):
    """δ = -inf is drawn one gap left of the smallest finite δ."""
    deltas = np.asarray(deltas, float)
    finite = deltas[np.isfinite(deltas)]
    lo = finite.min() if len(finite) else 0
    return np.where(np.isneginf(deltas), lo - INF_GAP, deltas)


XLABEL = "δ added to sink score (negative = weaker sink)"


def delta_axis(ax, deltas, zero_line=True):
    deltas = sorted(set(deltas) | {0.0})
    ax.set_xticks(x_of(deltas))
    ax.set_xticklabels(["−∞" if np.isneginf(d) else f"{d:g}" for d in deltas])
    if zero_line:
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)


def watermark(fig, text):
    if text:
        fig.text(0.5, 0.5, text, ha="center", va="center", rotation=20,
                 fontsize=28, color=GRAY, alpha=0.25, zorder=10)


def families(df):
    return sorted(set(df.high_condition))


EXP1_LABEL = {"sink_rel": "relative sink score", "sink_score": "sink score", "sink_mass": "sink mass"}


def fig_exp1(heads, family_list, metric="sink_rel"):
    """Per retrieval head: paired rise in a sink metric from low to high similarity, δ = 0."""
    fig, axes = plt.subplots(1, len(family_list), figsize=(3.4 * len(family_list), 3.2), squeeze=False)
    for ax, family in zip(axes[0], family_list):
        t = stats.exp1_per_head(heads, family, metric, b=2000).sort_values("diff")
        y = np.arange(len(t))
        ax.errorbar(t["diff"], y, xerr=[t["diff"] - t.lo, t.hi - t["diff"]],
                    fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1, capsize=0, markersize=3)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([f"L{l}H{h}" for l, h in zip(t.layer, t["head"])], fontsize=5 if len(t) > 20 else 7)
        ax.set_xlabel(f"{EXP1_LABEL.get(metric, metric)}, {family} − low")
        ax.set_title(f"{family} pairs", color=INK)
    fig.suptitle(f"Exp 1: does the {EXP1_LABEL.get(metric, metric)} rise with distractor similarity?", color=INK)
    return fig


def fig_delta_sweep(results, family_list, head_set="retrieval", control="none", metric="logit_margin"):
    """Δ vs δ by condition, with 95% CIs over pairs."""
    m = stats.with_baseline(results, metric)
    m = m[(m.head_set == head_set) & (m.control == control)]
    fig, axes = plt.subplots(1, len(family_list), figsize=(3.6 * len(family_list), 3), sharey=True, squeeze=False)
    for ax, family in zip(axes[0], family_list):
        for cond, label in [("low", "low similarity"), (family, "high similarity"), ("nodist", "no distractors")]:
            color, marker = COND_STYLE["high" if cond == family else cond]
            pts = []
            for delta, g in m[(m.high_condition == family) & (m.condition == cond)].groupby("delta"):
                r = stats.bootstrap_mean(g.Delta, g.pair_id, b=2000)
                pts.append((delta, r["estimate"], r["lo"], r["hi"]))
            pts.append((0.0, 0.0, 0.0, 0.0))
            d, est, lo, hi = map(np.array, zip(*sorted(pts)))
            ax.fill_between(x_of(d), lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(x_of(d), est, color=color, marker=marker, label=label)
        delta_axis(ax, m.delta)
        ax.set_title(f"{family} pairs", color=INK)
    axes[0][0].set_ylabel(f"Δ {metric.replace('_', ' ')}")
    axes[0][-1].legend(loc="best")
    fig.supxlabel(XLABEL, fontsize=9, color=INK)
    fig.suptitle(f"Effect of sink strength ({head_set} heads)", color=INK)
    return fig


def fig_interaction(table, family_list, sesoi_frac=0.2):
    """Δ_interaction vs δ for retrieval heads, controls, and random head sets."""
    fig, axes = plt.subplots(1, len(family_list), figsize=(3.6 * len(family_list), 3), sharey=True, squeeze=False)
    for ax, family in zip(axes[0], family_list):
        t = table[table.family == family]
        gap = t.interference_gap.iloc[0]
        zero = t.drop_duplicates(["head_set", "control"]).assign(delta=0.0, interaction=0.0, lo=0.0, hi=0.0)
        t = pd.concat([t, zero])
        ax.axhspan(-sesoi_frac * gap, sesoi_frac * gap, color=GRID, alpha=0.6, lw=0,
                   label=f"±{int(sesoi_frac * 100)}% of interference gap")
        random_sets = sorted(h for h in set(t.head_set) if h.startswith("random"))
        for i, hs in enumerate(random_sets):
            r = t[(t.head_set == hs) & (t.control == "none")].sort_values("delta")
            ax.plot(x_of(r.delta), r.interaction, color=GRAY, lw=1, alpha=0.7,
                    label="random heads" if i == 0 else None)
        for (hs, control), (color, marker, label) in CONFIG_STYLE.items():
            r = t[(t.head_set == hs) & (t.control == control)].sort_values("delta")
            if r.empty:
                continue
            ax.fill_between(x_of(r.delta), r.lo, r.hi, color=color, alpha=0.15, lw=0)
            ax.plot(x_of(r.delta), r.interaction, color=color, marker=marker, label=label)
        delta_axis(ax, t.delta)
        ax.set_title(f"{family} pairs", color=INK)
    axes[0][0].set_ylabel("Δ_interaction (high − low)")
    axes[0][-1].legend(loc="best", fontsize=7)
    fig.supxlabel(XLABEL, fontsize=9, color=INK)
    fig.suptitle("Does the sink's effect depend on similarity?", color=INK)
    return fig


def fig_robustness(results, family_list, delta, head_set="retrieval", control="none"):
    """Δ_interaction at one δ under each ceiling/floor treatment; one row per outcome scale."""
    metrics_ = [("logit_margin", "logit margin"), ("logodds_target", "log-odds")]
    fig, axes = plt.subplots(len(metrics_), len(family_list), figsize=(3.6 * len(family_list), 3.6),
                             sharey=True, squeeze=False)
    for row, (metric, name) in enumerate(metrics_):
        m = stats.with_baseline(results, metric)
        m = m[(m.head_set == head_set) & (m.control == control) & (m.delta == delta)]
        for ax, family in zip(axes[row], family_list):
            matched = stats.matched_interaction(m, family, metric, b=500)
            res = [("unadjusted", stats.interaction(m, family, b=2000)),
                   (f"baseline-matched\n({matched['high_covered']:.0%} of high covered)", matched),
                   ("baseline-adjusted", stats.adjusted_interaction(m, family, metric, b=500))]
            y = np.arange(len(res))[::-1]
            for yi, (_, r) in zip(y, res):
                ax.errorbar(r["estimate"], yi, xerr=[[r["estimate"] - r["lo"]], [r["hi"] - r["estimate"]]],
                            fmt="o", color=BLUE, elinewidth=1)
            ax.axvline(0, color=MUTED, lw=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels([n for n, _ in res], fontsize=7)
            ax.set_ylim(-0.6, len(res) - 0.4)
            ax.set_title(f"{family} pairs, {name}", color=INK, fontsize=9)
    fig.supxlabel("Δ_interaction (high − low), 95% CI over pairs", fontsize=9, color=INK)
    fig.suptitle(f"Ceiling/floor robustness at δ = {delta:g}", color=INK)
    return fig


def fig_baseline_overlap(results, family_list, metric="logit_margin", head_set="retrieval"):
    """δ=0 distributions of high and low prompts; matched comparisons need these to overlap."""
    b = results[(results.experiment != "patch") & (results.delta == 0) & (results.control == "none")
                & (results.head_set == head_set)]
    fig, axes = plt.subplots(1, len(family_list), figsize=(3.6 * len(family_list), 2.8), sharey=True, squeeze=False)
    for ax, family in zip(axes[0], family_list):
        g = b[b.high_condition == family]
        bins = np.linspace(g[metric].min(), g[metric].max(), 31)
        for cond, label in [("low", "low similarity"), (family, "high similarity")]:
            ax.hist(g[g.condition == cond][metric], bins, color=COND_STYLE["high" if cond == family else cond][0],
                    alpha=0.5, label=label)
        ov = stats.baseline_overlap(results, family, metric, head_set=head_set)
        ax.set_title(f"{family} pairs (overlap {ov['overlap_coef']:.2f})", color=INK)
        ax.set_xlabel(f"{metric.replace('_', ' ')} at δ = 0")
    axes[0][0].set_ylabel("prompts")
    axes[0][-1].legend(loc="best", fontsize=7)
    return fig


def fig_intrusion(results, family_list, head_set="retrieval", control="none"):
    """Fraction of errors that returned another record's value, vs δ."""
    r = results[(results.head_set == head_set) & (results.control == control)]
    fig, axes = plt.subplots(1, len(family_list), figsize=(3.6 * len(family_list), 3), sharey=True, squeeze=False)
    for ax, family in zip(axes[0], family_list):
        for cond in ["low", family]:
            color, marker = COND_STYLE["high" if cond == family else cond]
            g = r[(r.high_condition == family) & (r.condition == cond)]
            pts = sorted((d, stats.intrusion_rate(x)) for d, x in g.groupby("delta"))
            d, rate = map(np.array, zip(*pts))
            ax.plot(x_of(d), rate, color=color, marker=marker,
                    label="low similarity" if cond == "low" else "high similarity")
        delta_axis(ax, r.delta)
        ax.set_ylim(0, 1)
        ax.set_title(f"{family} pairs", color=INK)
    axes[0][0].set_ylabel("intrusion rate (of errors)")
    axes[0][-1].legend(loc="best")
    fig.supxlabel(XLABEL, fontsize=9, color=INK)
    return fig


def fig_ppl(ppl):
    """WikiText-2 perplexity vs δ; δ applied at every position (upper bound on damage)."""
    fig, ax = plt.subplots(figsize=(3.6, 3))
    for i, hs in enumerate(sorted(h for h in set(ppl.head_set) if h.startswith("random"))):
        r = ppl[(ppl.head_set == hs) & (ppl.control == "none")].sort_values("delta")
        ax.plot(x_of(r.delta), r.ppl, color=GRAY, lw=1, alpha=0.7, label="random heads" if i == 0 else None)
    for (hs, control), (color, marker, label) in CONFIG_STYLE.items():
        r = ppl[(ppl.head_set == hs) & (ppl.control == control)].sort_values("delta")
        if len(r):
            ax.plot(x_of(r.delta), r.ppl, color=color, marker=marker, label=label)
    delta_axis(ax, ppl.delta, zero_line=False)
    ax.set_xlabel(XLABEL)
    ax.axhline(ppl[ppl.delta == 0].ppl.mean(), color=MUTED, lw=0.8, ls="--", label="unmodified")
    ax.set_ylabel("WikiText-2 perplexity")
    ax.legend(loc="best", fontsize=7)
    return fig


REGIONS = [("sink_mass", "sink", BLUE, "o"), ("attn_target", "target value", ORANGE, "s"),
           ("attn_distractors", "distractor values", AQUA, "^"), ("attn_punct", "punctuation", "#eda100", "D"),
           ("attn_filler", "filler", "#e87ba4", "v"), ("attn_other", "other", "#008300", "P")]


def fig_attention_shift(results, family_list, head_set="retrieval", control="none"):
    """Where attention goes as the sink changes: change in each region's mass vs δ (high prompts)."""
    fig, axes = plt.subplots(1, len(family_list), figsize=(3.6 * len(family_list), 3), sharey=True, squeeze=False)
    for ax, family in zip(axes[0], family_list):
        for col, label, color, marker in REGIONS:
            m = stats.with_baseline(results, col)
            m = m[(m.head_set == head_set) & (m.control == control) & (m.condition == family)]
            pts = sorted([(0.0, 0.0)] + [(d, g.Delta.mean()) for d, g in m.groupby("delta")])
            d, v = map(np.array, zip(*pts))
            ax.plot(x_of(d), v, color=color, marker=marker, label=label)
        delta_axis(ax, results.delta.dropna())
        ax.set_title(f"{family} prompts", color=INK)
    axes[0][0].set_ylabel("Δ attention mass at answer position")
    axes[0][-1].legend(loc="best", fontsize=7)
    fig.supxlabel(XLABEL, fontsize=9, color=INK)
    fig.suptitle(f"Where the sink's attention goes ({head_set} heads)", color=INK)
    return fig


def fig_patch(patch):
    """Share of the low − high margin gap closed by matched sink-weight patching."""
    patch = patch.dropna(subset=["share"])
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    if patch.empty:
        ax.text(0.5, 0.5, "no family has a gap clearly above 0;\nsee gain in patch.csv", ha="center",
                va="center", transform=ax.transAxes, color=MUTED)
        ax.set_axis_off()
        return fig
    y = np.arange(len(patch))[::-1]
    share, lo, hi = (patch[c].to_numpy() for c in ("share", "lo", "hi"))
    ax.errorbar(share, y, xerr=[share - lo, hi - share], fmt="o", color=BLUE)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.axvline(1, color=MUTED, lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{f} pairs" for f in patch.family])
    ax.set_ylim(-0.7, len(patch) - 0.3)
    ax.set_xlabel("share of similarity gap closed by patching")
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="directory with results/head_stats/ppl .parquet")
    p.add_argument("--out", required=True)
    p.add_argument("--delta", type=float, default=-2.0, help="δ for the robustness figure")
    p.add_argument("--placeholder", action="store_true", help="same as --watermark 'PLACEHOLDER — fake data'")
    p.add_argument("--exp1-metric", default="sink_rel", choices=list(EXP1_LABEL))
    p.add_argument("--watermark", help="text stamped across every figure, e.g. 'PILOT'")
    args = p.parse_args()
    mark = args.watermark or ("PLACEHOLDER — fake data" if args.placeholder else None)

    data = Path(args.data)
    results = pd.read_parquet(data / "results.parquet")
    heads = pd.read_parquet(data / "head_stats.parquet") if (data / "head_stats.parquet").exists() else None
    ppl = pd.read_parquet(data / "ppl.parquet") if (data / "ppl.parquet").exists() else None
    models = sorted(results.model.unique())
    # pair_ids repeat across models, so each model is analysed on its own
    for model in models:
        pick = lambda df: None if df is None else df[df.model == model]
        out = Path(args.out) / model if len(models) > 1 else Path(args.out)
        report(results[results.model == model], pick(heads), pick(ppl), out, args, mark)


def report(results, heads, ppl, out, args, mark):
    out.mkdir(parents=True, exist_ok=True)
    fam = families(results)

    def save_csv(df, name):
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"wrote {out / name}.csv")

    table = stats.interaction_table(results)
    save_csv(pd.concat([table] + [stats.interaction_table(results, m) for m in ("logodds_target", "correct")]),
             "interaction_table")
    save_csv(pd.DataFrame([stats.baseline_overlap(results, f) for f in fam]), "baseline_overlap")
    if (results.control == "output_scale").any():
        scaled = sorted(d for d in results[results.control == "output_scale"].delta.dropna().unique() if d != 0)
        save_csv(pd.DataFrame([stats.vs_output_scale(results, f, d) for f in fam for d in scaled]),
                 "vs_output_scale")
    is_random = results.head_set.str.startswith("random")
    if is_random.any():
        # only the δ values the random sets were run at (they may use a subset of the main grid)
        sweep = sorted(d for d in results[is_random].delta.dropna().unique() if d != 0)
        save_csv(pd.DataFrame([stats.vs_random(results, f, d) for f in fam for d in sweep]), "vs_random")
    patch = None
    if (results.experiment == "patch").any():
        patch = pd.DataFrame([stats.patch_effect(results, f) for f in fam])
        save_csv(patch, "patch")
    exp1_metrics = [m for m in EXP1_LABEL if m in results]
    exp1 = [stats.exp1_head_set(results, f, m) for f in fam for m in exp1_metrics]
    save_csv(pd.DataFrame(exp1), "exp1_head_set")
    if heads is not None:
        save_csv(pd.concat([stats.exp1_per_head(heads, f, m) for f in fam for m in exp1_metrics if m in heads]),
                 "exp1_per_head")

    figs = {"delta_sweep": fig_delta_sweep(results, fam), "interaction": fig_interaction(table, fam),
            "robustness": fig_robustness(results, fam, args.delta), "intrusion": fig_intrusion(results, fam),
            "attention_shift": fig_attention_shift(results, fam),
            "baseline_overlap": fig_baseline_overlap(results, fam)}
    if heads is not None:
        # head_stats may cover every head (interventions/run.py); plot only the chosen head set
        shown = heads[heads.in_retrieval] if "in_retrieval" in heads else heads
        figs["exp1_heads"] = fig_exp1(shown, fam, args.exp1_metric)
    if patch is not None:
        figs["patch"] = fig_patch(patch)
    if ppl is not None and len(ppl):
        figs["perplexity"] = fig_ppl(ppl)
    for name, fig in figs.items():
        watermark(fig, mark)
        fig.savefig(out / f"{name}.png")
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
        print(f"wrote {out / name}.png")


if __name__ == "__main__":
    main()
