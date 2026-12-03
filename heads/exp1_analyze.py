"""Exp 1 analysis on the EVAL split: do sink scores in retrieval heads rise from low to high similarity?

Inputs: heads/runs/<model>/eval_{prompts,head_stats}.parquet (exp1_capture.py) and
heads/results/<model>/head_sets.json (select_heads.py, calib only).

Outputs:
  heads/runs/<model>/exp1/results.parquet, head_stats.parquet   results-schema tables for analysis/
  heads/results/<model>/exp1/  (small, committed)
    accuracy.csv        eval accuracy / intrusion by condition (is there interference to explain?)
    head_set.csv        set-average paired high - low change, CI over pairs, per set / family / metric
    vs_random.csv       each set against 1000 size-matched random head sets (rank p, paired CI of the gap)
    per_head.csv        per head (retrieval + needle heads): change, CI, sign-flip p, BH q
    exp1_<set>.png/pdf  per-head figure (analysis/plots.fig_exp1, raw sink score)

Metrics: sink_score (raw pre-softmax, the planned measure), sink_rel (= logit of sink_mass, immune to a
uniform shift of all scores) and sink_mass. All at δ = 0, answer position, value-token convention.

Usage: python heads/exp1_analyze.py --model qwen2.5-1.5b
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import stats  # noqa: E402

METRICS = ["sink_score", "sink_rel", "sink_mass"]
AVG_COLS = METRICS + ["qk_margin", "attn_target", "attn_distractors", "attn_punct", "attn_filler", "attn_other"]
PROMPT_KEY = ["model", "pair_id", "condition", "high_condition", "split", "target_slot", "N"]
B = 10_000
N_RANDOM = 1_000  # size-matched random head sets for the rank test (Exp 2 uses random_0..9 from head_sets.json)


def head_set_rows(heads, prompts, name, members):
    """results-schema rows for one head set: head-averaged attention + the prompt's output metrics."""
    sel = heads.set_index(["layer", "head"]).loc[members].reset_index()
    avg = sel.groupby(PROMPT_KEY, as_index=False)[AVG_COLS].mean()
    run = sel.drop_duplicates(PROMPT_KEY)[PROMPT_KEY + ["intervened_pos", "git_commit", "timestamp"]]
    out = prompts.merge(avg, on=PROMPT_KEY).merge(run, on=PROMPT_KEY)
    return out.assign(experiment="exp1", head_set=name, control="none", delta=0.0)


def pair_diffs(results, family, metric, head_set):
    sub = results[(results.head_set == head_set) & (results.high_condition == family)]
    w = sub.pivot_table(index="pair_id", columns="condition", values=metric)[["low", family]].dropna()
    return w[family] - w["low"]


def sign_flip_p(x, b=B, seed=0):
    """Two-sided paired sign-flip test of mean(x) = 0."""
    x = np.asarray(x, float)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(b, len(x)))
    null = np.abs((signs * x).mean(1))
    return float((1 + (null >= abs(x.mean())).sum()) / (1 + b))


def bh(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    args = p.parse_args()

    runs = ROOT / "heads" / "runs" / args.model
    res_dir = ROOT / "heads" / "results" / args.model / "exp1"
    res_dir.mkdir(parents=True, exist_ok=True)
    (runs / "exp1").mkdir(exist_ok=True)

    prompts = pd.read_parquet(runs / "eval_prompts.parquet")
    heads = pd.read_parquet(runs / "eval_head_stats.parquet")
    assert set(heads.split) == {"eval"}
    cfg = json.loads((ROOT / "heads" / "results" / args.model / "head_sets.json").read_text())
    sets = {k: [(h["layer"], h["head"]) for h in v] for k, v in cfg["head_sets"].items()}
    for t in ("sink-parking", "distractor-captured"):
        members = [(l, h) for l, h in sets["retrieval"] if cfg["types"][f"L{l}H{h}"] == t]
        if members:
            sets[f"retrieval_{t}"] = members
    families = sorted(set(prompts.high_condition))

    # Accuracy / intrusion by condition
    acc = prompts.groupby(["high_condition", "condition"]).agg(
        n=("correct", "size"), accuracy=("correct", "mean"), intrusion=("intrusion", "mean"),
        logit_margin=("logit_margin", "mean")).reset_index()
    acc.to_csv(res_dir / "accuracy.csv", index=False)
    print(acc.to_string(index=False))

    # Results-schema tables
    results = pd.concat([head_set_rows(heads, prompts, k, v) for k, v in sets.items()], ignore_index=True)
    results.to_parquet(runs / "exp1" / "results.parquet", index=False)
    keep = set(sets["retrieval"]) | set(sets["needle"])
    hs = heads[[(l, h) in keep for l, h in zip(heads.layer, heads["head"])]]
    hs.to_parquet(runs / "exp1" / "head_stats.parquet", index=False)

    # Set-average change
    rows = [{**stats.exp1_head_set(results, f, m, hset, b=B), "n_heads": len(sets[hset])}
            for hset in sets for f in families for m in METRICS]
    for r in rows:
        d = pair_diffs(results, r["family"], r["metric"], r["head_set"])
        r["p_signflip"] = sign_flip_p(d)
    hsets = pd.DataFrame(rows)
    hsets.to_csv(res_dir / "head_set.csv", index=False)

    # Each set vs N_RANDOM size-matched random sets drawn from heads outside it. A set's paired
    # high - low change is the mean over its heads of each head's paired change, so random sets
    # come from a [head, pair] matrix without rebuilding result rows.
    rng = np.random.default_rng(0)
    all_heads = sorted(set(zip(heads.layer, heads["head"])))
    vr = []
    for f in families:
        sub = heads[(heads.high_condition == f) & heads.condition.isin(["low", f])]
        for m in METRICS:
            w = sub.pivot_table(index=["layer", "head"], columns=["pair_id", "condition"], values=m)
            mat = (w.xs(f, axis=1, level="condition") - w.xs("low", axis=1, level="condition")).loc[all_heads]
            for target in [k for k in sets if k.startswith("retrieval")] + ["needle"]:
                members = set(sets[target])
                pool = np.array([i for i, x in enumerate(all_heads) if x not in members])
                idx = np.stack([rng.choice(pool, len(members), replace=False) for _ in range(N_RANDOM)])
                rand_pair = mat.to_numpy()[idx].mean(1)              # [N_RANDOM, pairs]
                ret_pair = mat.loc[sorted(members)].to_numpy().mean(0)  # [pairs]
                ret, rand_means = ret_pair.mean(), rand_pair.mean(1)
                diff = ret_pair - rand_pair.mean(0)
                bs = stats.bootstrap_mean(diff, mat.columns.to_numpy(), B)
                vr.append({"head_set": target, "family": f, "metric": m, "n_heads": len(members),
                           "target": float(ret), "random_mean": float(rand_means.mean()),
                           "random_q025": float(np.quantile(rand_means, 0.025)),
                           "random_q975": float(np.quantile(rand_means, 0.975)),
                           "diff": bs["estimate"], "lo": bs["lo"], "hi": bs["hi"], "n_random": N_RANDOM,
                           # two-sided: share of random sets at least as extreme as the target set
                           "p_rank": float((1 + (np.abs(rand_means) >= abs(ret)).sum()) / (1 + N_RANDOM))})
    pd.DataFrame(vr).to_csv(res_dir / "vs_random.csv", index=False)

    # Per head, with multiple-testing correction within (set, family, metric)
    per = []
    for name in ["retrieval", "needle"]:
        sub = hs[[(l, h) in set(sets[name]) for l, h in zip(hs.layer, hs["head"])]]
        for f in families:
            for m in METRICS:
                t = stats.exp1_per_head(sub, f, m, b=B)
                ps = []
                for _, r in t.iterrows():
                    g = sub[(sub.layer == r.layer) & (sub["head"] == r["head"]) & (sub.high_condition == f)]
                    w = g.pivot_table(index="pair_id", columns="condition", values=m)[["low", f]].dropna()
                    ps.append(sign_flip_p((w[f] - w["low"]).to_numpy()))
                t["p_signflip"], t["q_bh"] = ps, bh(ps)
                t["head_set"] = name
                t["type"] = [cfg["types"].get(f"L{l}H{h}", "") if name == "retrieval" else ""
                             for l, h in zip(t.layer, t["head"])]
                per.append(t)
    pd.concat(per).to_csv(res_dir / "per_head.csv", index=False)

    import matplotlib.pyplot as plt
    import plots

    for name in ["retrieval", "needle"]:
        sub = hs[[(l, h) in set(sets[name]) for l, h in zip(hs.layer, hs["head"])]]
        fig = plots.fig_exp1(sub, families)
        fig.savefig(res_dir / f"exp1_{name}.png")
        fig.savefig(res_dir / f"exp1_{name}.pdf")
        plt.close(fig)

    show = hsets[hsets.head_set.isin(["retrieval", "retrieval_sink-parking", "retrieval_distractor-captured", "needle"])]
    print(show[["head_set", "family", "metric", "diff", "lo", "hi", "p_signflip", "n_heads"]].round(4).to_string(index=False))
    print(f"wrote {res_dir}")


if __name__ == "__main__":
    main()
