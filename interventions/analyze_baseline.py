"""Baseline (δ = 0) summary for a run directory: per-condition accuracy, margin, log-odds, intrusions and
attention at the answer position, plus Exp 1 (sink high − low) for the head set and per head, with 95%
bootstrap CIs over prompt pairs (analysis/stats.py).

Usage: python interventions/analyze_baseline.py interventions/results/eval_N8_baseline [--b 10000]
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import stats  # noqa: E402

pd.set_option("display.width", 220)


def load(d, name):
    files = [f for f in sorted(glob.glob(str(Path(d) / f"{name}*.parquet"))) if "extra" not in f]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def ci(values, pair_ids, b):
    r = stats.bootstrap_mean(values, pair_ids, b=b)
    return f"{r['estimate']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--b", type=int, default=10000)
    a = p.parse_args()
    res, hs = load(a.dir, "results"), load(a.dir, "head_stats")
    base = res[(res.delta == 0) & (res.head_set == "retrieval") & (res.control == "none") & (res.experiment == "exp2")]
    print(f"### {a.dir}: {len(base)} prompts, {base.pair_id.nunique()} pairs")

    print("\n## Per condition (mean, 95% CI over pairs)")
    for (f, c), g in base.groupby(["high_condition", "condition"]):
        err = g[~g.correct]
        intr = f"{err.intrusion.mean():.2f} ({err.intrusion.sum()}/{len(err)})" if len(err) else "–"
        print(f"  {f:3s} {c:6s} n={len(g)}  acc {ci(g.correct.astype(float), g.pair_id, a.b)}  "
              f"margin {ci(g.logit_margin, g.pair_id, a.b)}  logodds {g.logodds_target.mean():.2f}  intrusion/errors {intr}")
        print(f"      attention: sink {g.sink_mass.mean():.3f}  target {g.attn_target.mean():.3f}  distractors "
              f"{g.attn_distractors.mean():.3f}  filler {g.attn_filler.mean():.3f}  punct {g.attn_punct.mean():.3f}  "
              f"other {g.attn_other.mean():.3f}  qk_margin {g.qk_margin.mean():.2f}")

    print("\n## Interference gap: low − high (paired), and high − low differences")
    for f in sorted(base.high_condition.unique()):
        w = base[base.high_condition == f].pivot_table(index="pair_id", columns="condition",
                                                       values=["correct", "logit_margin", "sink_mass", "sink_score",
                                                               "attn_target", "attn_distractors"])
        for metric in ["correct", "logit_margin", "attn_target", "attn_distractors", "sink_mass", "sink_score"]:
            d = (w[metric][f] - w[metric]["low"]).dropna()
            r = stats.bootstrap_mean(d.to_numpy().astype(float), d.index.to_numpy(), b=a.b)
            print(f"  {f}: {metric:16s} high − low {r['estimate']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]")

    print("\n## Exp 1 per head (retrieval set), sink score and weight, high − low")
    h = hs[hs.in_retrieval] if "in_retrieval" in hs else hs
    for f in sorted(h.high_condition.unique()):
        t1 = stats.exp1_per_head(h, f, metric="sink_score", b=2000).set_index(["layer", "head"])
        t2 = stats.exp1_per_head(h, f, metric="sink_mass", b=2000).set_index(["layer", "head"])
        t = t1[["diff", "lo", "hi"]].join(t2[["diff", "lo", "hi"]], lsuffix="_score", rsuffix="_mass")
        base_mass = h[(h.high_condition == f) & (h.condition == "low")].groupby(["layer", "head"]).sink_mass.mean()
        t["mass_low"] = base_mass
        print(f"  {f}:")
        print(t.sort_values("diff_mass").round(4).to_string())
        up = ((t.lo_mass > 0)).sum(); down = (t.hi_mass < 0).sum()
        print(f"  {f}: sink weight rises reliably in {up} heads, falls in {down}, of {len(t)}")


if __name__ == "__main__":
    main()
