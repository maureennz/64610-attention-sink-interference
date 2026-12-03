"""Δ, Δ_interaction, bootstrap CIs over prompt pairs, ceiling/floor checks, equivalence."""
import numpy as np
import pandas as pd

PROMPT = ["model", "pair_id", "condition", "high_condition"]
CONFIG = ["experiment", "head_set", "control"]
B = 10_000


def with_baseline(df, metric="logit_margin", delta=None):
    """δ-sweep rows at δ != 0 joined to their δ=0 row; adds `<metric>_0` and `Delta`."""
    df = df[df.experiment != "patch"]
    base = df[df.delta == 0][PROMPT + CONFIG + [metric]]
    mod = df[(df.delta != 0) & df.delta.notna()] if delta is None else df[df.delta == delta]
    m = mod.merge(base, on=PROMPT + CONFIG, suffixes=("", "_0"), validate="many_to_one")
    if len(m) < len(mod):
        raise ValueError(f"{len(mod) - len(m)} rows have no δ=0 baseline with the same config")
    return m.assign(Delta=m[metric].astype(float) - m[f"{metric}_0"].astype(float))


def _resample(pair_ids, b, rng):
    ids = np.unique(pair_ids)
    return ids, rng.integers(0, len(ids), size=(b, len(ids)))


def bootstrap_mean(values, pair_ids, b=B, seed=0, alpha=0.05):
    """Mean of per-pair means, with a percentile CI from resampling pairs."""
    s = pd.Series(np.asarray(values, float)).groupby(np.asarray(pair_ids)).mean()
    idx = np.random.default_rng(seed).integers(0, len(s), size=(b, len(s)))
    boots = s.to_numpy()[idx].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(s.mean()), "lo": float(lo), "hi": float(hi), "n_pairs": len(s), "boots": boots}


def interaction(m, family, b=B, seed=0, alpha=0.05):
    """Δ_interaction = E[Δ(high)] − E[Δ(low)], paired on pair_id. m: one config, one δ."""
    sub = m[(m.high_condition == family) & m.condition.isin(["low", family])]
    d = sub.pivot_table(index="pair_id", columns="condition", values="Delta").dropna()
    diff = d[family] - d["low"]
    return bootstrap_mean(diff.to_numpy(), diff.index.to_numpy(), b, seed, alpha)


def matched_interaction(m, family, metric="logit_margin", n_bins=5, b=2_000, seed=0, alpha=0.05):
    """Δ_interaction comparing high and low prompts with similar δ=0 baselines.

    Bins are quantiles of the pooled baseline; within-bin differences are weighted by the
    number of high prompts, i.e. low prompts are reweighted to the high baseline distribution.
    Addresses removable interactions (Loftus 1978) from the two conditions starting at
    different points on the scale.
    """
    sub = m[(m.high_condition == family) & m.condition.isin(["low", family])].copy()
    base = f"{metric}_0"
    edges = np.unique(np.quantile(sub[base], np.linspace(0, 1, n_bins + 1)))
    sub["bin"] = np.clip(np.searchsorted(edges, sub[base], side="right") - 1, 0, len(edges) - 2)
    sub["high"] = sub.condition == family

    def stat(s):
        g = s.groupby(["bin", "high"]).Delta.agg(["mean", "size"]).unstack("high")
        g = g.dropna()
        if g.empty:
            return np.nan
        w = g[("size", True)]
        return float(((g[("mean", True)] - g[("mean", False)]) * w).sum() / w.sum())

    est = stat(sub)
    both = sub.groupby("bin").high.agg(lambda h: h.any() and not h.all())
    covered = float(sub[sub.high].bin.map(both).mean())
    rng = np.random.default_rng(seed)
    ids, idx = _resample(sub.pair_id, b, rng)
    by_pair = {p: g for p, g in sub.groupby("pair_id")}
    boots = np.array([stat(pd.concat([by_pair[ids[i]] for i in row])) for row in idx])
    lo, hi = np.nanquantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"estimate": est, "lo": float(lo), "hi": float(hi), "n_pairs": len(ids), "boots": boots,
            "high_covered": covered}


def baseline_overlap(df, family, metric="logit_margin", n_bins=5, head_set="retrieval"):
    """How much the δ=0 high and low baselines overlap; matched_interaction is only as good as this."""
    b = df[(df.experiment != "patch") & (df.delta == 0) & (df.control == "none") & (df.head_set == head_set)
           & (df.high_condition == family) & df.condition.isin(["low", family])]
    hi, lo = b[b.condition == family][metric], b[b.condition == "low"][metric]
    edges = np.unique(np.quantile(b[metric], np.linspace(0, 1, n_bins + 1)))
    counts = [np.histogram(x, edges)[0] for x in (hi, lo)]
    grid = np.linspace(b[metric].min(), b[metric].max(), 51)
    ph, pl = (np.histogram(x, grid)[0] / len(x) for x in (hi, lo))
    return {"family": family, "metric": metric, "mean_high": float(hi.mean()), "mean_low": float(lo.mean()),
            "low_in_high_range": float(lo.between(*hi.quantile([0.05, 0.95])).mean()),
            "high_in_low_range": float(hi.between(*lo.quantile([0.05, 0.95])).mean()),
            "overlap_coef": float(np.minimum(ph, pl).sum()),
            "min_low_per_bin": int(counts[1].min()), "min_high_per_bin": int(counts[0].min()),
            "n_high": len(hi), "n_low": len(lo)}


def adjusted_interaction(m, family, metric="logit_margin", b=2_000, seed=0, alpha=0.05):
    """Coefficient on `high` in OLS Δ ~ 1 + high + baseline, bootstrapped over pairs."""
    sub = m[(m.high_condition == family) & m.condition.isin(["low", family])]
    X = np.column_stack([np.ones(len(sub)), (sub.condition == family).to_numpy(float), sub[f"{metric}_0"]])
    y = sub.Delta.to_numpy()

    def coef(rows):
        return np.linalg.lstsq(X[rows], y[rows], rcond=None)[0][1]

    pairs = sub.pair_id.to_numpy()
    ids, idx = _resample(pairs, b, np.random.default_rng(seed))
    rows_of = {p: np.flatnonzero(pairs == p) for p in ids}
    boots = np.array([coef(np.concatenate([rows_of[ids[i]] for i in row])) for row in idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(coef(np.arange(len(sub)))), "lo": float(lo), "hi": float(hi),
            "n_pairs": len(ids), "boots": boots}


def interference_gap(df, family, metric="logit_margin"):
    """Unmodified mean margin of low minus high prompts: the size of the interference effect."""
    base = df[(df.delta == 0) & (df.high_condition == family) & (df.control == "none")]
    base = base.drop_duplicates(PROMPT)
    means = base.groupby("condition")[metric].mean()
    return float(means["low"] - means[family])


def verdict(result, sesoi):
    """'effect' if the 95% CI excludes 0, 'equivalent' if the 90% CI is inside ±sesoi (TOST)."""
    if result["lo"] > 0 or result["hi"] < 0:
        return "effect"
    lo90, hi90 = np.nanquantile(result["boots"], [0.05, 0.95])
    if np.isfinite(sesoi) and sesoi > 0 and -sesoi < lo90 and hi90 < sesoi:
        return "equivalent"
    return "inconclusive"


def intrusion_rate(df):
    """Fraction of errors that returned another record's value (proposal §3.2)."""
    errors = ~df.correct.astype(bool)
    return float(df.intrusion[errors].mean()) if errors.any() else np.nan


def interaction_table(df, metric="logit_margin", sesoi_fracs=(0.1, 0.2, 0.3), b=B, seed=0):
    """One row per (config, δ, family): Δ by condition, Δ_interaction with CI and verdicts."""
    m = with_baseline(df, metric)
    rows = []
    df = df[df.experiment != "patch"]
    for key, g in m.groupby(["model"] + CONFIG + ["delta"]):
        for family in sorted(set(g.high_condition)):
            gap = interference_gap(df[df.model == key[0]], family, metric)
            res = interaction(g, family, b, seed)
            row = dict(zip(["model"] + CONFIG + ["delta"], key), family=family, metric=metric,
                       interaction=res["estimate"], lo=res["lo"], hi=res["hi"], n_pairs=res["n_pairs"],
                       interference_gap=gap)
            for c in ("low", family, "nodist"):
                d = g[(g.high_condition == family) & (g.condition == c)]
                if len(d):
                    r = bootstrap_mean(d.Delta, d.pair_id, b, seed)
                    row.update({f"Delta_{c if c != family else 'high'}": r["estimate"],
                                f"Delta_{c if c != family else 'high'}_lo": r["lo"],
                                f"Delta_{c if c != family else 'high'}_hi": r["hi"]})
            for f in sesoi_fracs:
                row[f"verdict_{int(f * 100)}pct"] = verdict(res, f * gap)
            rows.append(row)
    return pd.DataFrame(rows)


def _pair_diff(m, family):
    """Per pair Δ(high) − Δ(low) for one config and δ."""
    sub = m[(m.high_condition == family) & m.condition.isin(["low", family])]
    d = sub.pivot_table(index="pair_id", columns="condition", values="Delta").dropna()
    return d[family] - d["low"]


def vs_random(df, family, delta, metric="logit_margin", target="retrieval", b=B, seed=0):
    """Retrieval-head Δ_interaction against the random head sets, at one δ.

    `diff` is retrieval minus the mean of the random sets, paired on pair_id and bootstrapped;
    `p_rank` is (1 + #random sets with |Δ_interaction| >= retrieval's) / (1 + #random sets).
    """
    m = with_baseline(df, metric, delta)
    m = m[m.control == "none"]
    per_set = {hs: _pair_diff(g, family) for hs, g in m.groupby("head_set")}
    randoms = sorted(hs for hs in per_set if hs.startswith("random"))
    if target not in per_set or not randoms:
        raise ValueError(f"need {target} and random_* head sets at δ={delta}")
    rand = pd.concat([per_set[hs] for hs in randoms], axis=1).dropna()
    diff = (per_set[target] - rand.mean(1)).dropna()
    res = bootstrap_mean(diff.to_numpy(), diff.index.to_numpy(), b, seed)
    est = per_set[target].mean()
    rand_est = np.array([per_set[hs].mean() for hs in randoms])
    return {"family": family, "delta": delta, "metric": metric, "target": float(est),
            "random_mean": float(rand_est.mean()), "diff": res["estimate"], "lo": res["lo"], "hi": res["hi"],
            "n_random": len(randoms), "p_rank": float((1 + (np.abs(rand_est) >= abs(est)).sum()) / (1 + len(randoms)))}


def patch_effect(df, family, metric="logit_margin", head_set="retrieval", b=B, seed=0):
    """Share of the low − high gap closed by giving high prompts their low partner's sink weights.

    Patched rows: experiment == "patch", condition == family. Unpatched values are the δ=0 rows
    (control none) of the same head set. share = E[M_patch − M_high] / E[M_low − M_high], ratio of
    means bootstrapped over pairs.
    """
    base = df[(df.experiment != "patch") & (df.delta == 0) & (df.control == "none") & (df.head_set == head_set)
              & (df.high_condition == family)]
    w = base.pivot_table(index="pair_id", columns="condition", values=metric)
    patched = df[(df.experiment == "patch") & (df.head_set == head_set) & (df.condition == family)]
    w["patch"] = patched.set_index("pair_id")[metric]
    w = w[["low", family, "patch"]].dropna()
    gain = (w["patch"] - w[family]).to_numpy()
    gap = (w["low"] - w[family]).to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(w), size=(b, len(w)))
    gain_b, gap_b = gain[idx].mean(1), gap[idx].mean(1)
    gain_lo, gain_hi = np.quantile(gain_b, [0.025, 0.975])
    gap_lo, gap_hi = np.quantile(gap_b, [0.025, 0.975])
    out = {"family": family, "metric": metric, "gain": float(gain.mean()), "gain_lo": float(gain_lo),
           "gain_hi": float(gain_hi), "gap": float(gap.mean()), "gap_lo": float(gap_lo), "gap_hi": float(gap_hi),
           "share": np.nan, "lo": np.nan, "hi": np.nan, "n_pairs": len(w)}
    # A share of a gap that may be zero is meaningless; only report it when the gap is clearly positive.
    if gap_lo > 0:
        ratio = np.divide(gain_b, gap_b, out=np.full(b, np.nan), where=gap_b != 0)
        lo, hi = np.nanquantile(ratio, [0.025, 0.975])
        out.update(share=float(gain.mean() / gap.mean()), lo=float(lo), hi=float(hi))
    return out


def sign_flip_p(x, b=B, seed=0):
    """Two-sided paired sign-flip test of mean(x) = 0."""
    x = np.asarray(x, float)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(b, len(x)))
    null = np.abs((signs * x).mean(1))
    return float((1 + (null >= abs(x.mean())).sum()) / (1 + b))


def bh(p):
    """Benjamini–Hochberg q-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def exp1_per_head(heads, family, metric="sink_rel", b=B, seed=0):
    """Per head: paired mean of metric(high) − metric(low) at δ=0, with CI over pairs,
    sign-flip p-value, and BH q-value across heads."""
    sub = heads[(heads.high_condition == family) & heads.condition.isin(["low", family]) & (heads.delta == 0)]
    rows = []
    for (layer, head), g in sub.groupby(["layer", "head"]):
        w = g.pivot_table(index="pair_id", columns="condition", values=metric).dropna()
        d = (w[family] - w["low"]).to_numpy()
        r = bootstrap_mean(d, w.index.to_numpy(), b, seed)
        rows.append({"family": family, "layer": layer, "head": head, "metric": metric,
                     "diff": r["estimate"], "lo": r["lo"], "hi": r["hi"], "n_pairs": r["n_pairs"],
                     "p_signflip": sign_flip_p(d, b, seed)})
    out = pd.DataFrame(rows)
    if len(out):
        out["q_bh"] = bh(out.p_signflip)
    return out


def exp1_head_set(results, family, metric="sink_rel", head_set="retrieval", b=B, seed=0):
    """Head-set average of metric(high) − metric(low) at δ=0, paired on pair_id."""
    sub = results[(results.experiment != "patch") & (results.delta == 0) & (results.control == "none")
                  & (results.head_set == head_set) & (results.high_condition == family)]
    w = sub.pivot_table(index="pair_id", columns="condition", values=metric)[["low", family]].dropna()
    r = bootstrap_mean((w[family] - w["low"]).to_numpy(), w.index.to_numpy(), b, seed)
    return {"family": family, "head_set": head_set, "metric": metric, "diff": r["estimate"],
            "lo": r["lo"], "hi": r["hi"], "n_pairs": r["n_pairs"]}


def vs_output_scale(df, family, delta, metric="logit_margin", head_set="retrieval", b=B, seed=0):
    """Does moving the sink do more than rescaling the heads' output by the same factor?

    Paired on pair_id: sink intervention (control none) minus output_scale, for Δ on high prompts
    and for Δ_interaction. Near 0 means the sink acts as a gain on the heads' output.
    """
    m = with_baseline(df, metric, delta)
    m = m[(m.head_set == head_set) & (m.high_condition == family)]
    by = {c: m[m.control == c] for c in ("none", "output_scale")}
    if any(g.empty for g in by.values()):
        raise ValueError(f"need control none and output_scale for {head_set} at δ={delta}")
    high = {c: g[g.condition == family].set_index("pair_id").Delta for c, g in by.items()}
    inter = {c: _pair_diff(g, family) for c, g in by.items()}
    out = {"family": family, "delta": delta, "metric": metric, "head_set": head_set}
    for name, d in [("high", high), ("interaction", inter)]:
        diff = (d["none"] - d["output_scale"]).dropna()
        r = bootstrap_mean(diff.to_numpy(), diff.index.to_numpy(), b, seed)
        out.update({f"{name}_sink": float(d["none"].mean()), f"{name}_scale": float(d["output_scale"].mean()),
                    f"{name}_diff": r["estimate"], f"{name}_lo": r["lo"], f"{name}_hi": r["hi"]})
    out["n_pairs"] = r["n_pairs"]
    return out
