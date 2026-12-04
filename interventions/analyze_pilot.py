"""Summarise a pilot run directory with analysis/stats.py (pilot only; calibration prompts).

Merges shard files, then prints: baseline accuracy/margin, the δ sweep (Δ by condition and
Δ_interaction with 95% CIs), accuracy/intrusion/sink weight by δ, where attention goes, controls at
selected δ, random-set comparison, patching, perplexity, and the Exp 1 sink-score difference.

Usage: python interventions/analyze_pilot.py interventions/results/pilot_mixedN8_top16 [--b 2000]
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
pd.set_option("display.max_columns", 40)


def load(d, name):
    files = sorted(glob.glob(str(Path(d) / f"{name}*.parquet")))
    files = [f for f in files if Path(f).stem in (name, *(f"{name}_shard{k}" for k in range(16)))]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else None


def fmt(r):
    return f"{r['estimate']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--b", type=int, default=2000)
    p.add_argument("--family", default="lex")
    a = p.parse_args()
    res, extra, ppl = load(a.dir, "results"), load(a.dir, "results_extra"), load(a.dir, "ppl")
    fam = a.family
    print(f"### {a.dir}: {len(res)} rows, {res.pair_id.nunique()} pairs, head sets {sorted(res.head_set.unique())}")

    base = res[(res.delta == 0) & (res.head_set == "retrieval") & (res.control == "none") & (res.experiment == "exp2")]
    print("\n## Baseline (δ = 0)")
    print(base.groupby(["high_condition", "condition"]).agg(n=("correct", "size"), acc=("correct", "mean"),
          margin=("logit_margin", "mean"), sink_mass=("sink_mass", "mean"), attn_target=("attn_target", "mean"))
          .round(3).to_string())

    main_ = res[(res.head_set == "retrieval") & (res.control == "none") & (res.experiment == "exp2")]
    m = stats.with_baseline(main_)
    print(f"\n## δ sweep, retrieval heads, logit margin ({fam} family): Δ low / Δ high / Δ nodist, Δ_interaction [95% CI]")
    for d, g in m.groupby("delta"):
        g = g[g.high_condition == fam]
        parts = []
        for c in ["low", fam, "nodist"]:
            x = g[g.condition == c]
            parts.append(f"{x.Delta.mean():+.3f}")
        print(f"  δ={d:+5g}: Δ {' / '.join(parts)}   interaction {fmt(stats.interaction(g, fam, b=a.b))}")

    print(f"\n## Accuracy / intrusion rate (of errors) / sink weight by δ ({fam} family, retrieval heads)")
    sub = main_[main_.high_condition == fam]
    t = sub.groupby(["delta", "condition"]).agg(acc=("correct", "mean"), intr=("intrusion", "sum"),
                                                err=("correct", lambda s: (~s).sum()), sink=("sink_mass", "mean"),
                                                tgt=("attn_target", "mean"), dis=("attn_distractors", "mean"),
                                                fill=("attn_filler", "mean"), punct=("attn_punct", "mean"))
    t["intr_rate"] = t.intr / t.err.replace(0, np.nan)
    print(t.drop(columns=["intr", "err"]).round(3).unstack("condition").to_string())

    print(f"\n## Controls ({fam} family): Δ_interaction [95% CI] and mean Δ(high), by δ")
    for d in sorted(set(res.delta.dropna()) - {0}):
        line = [f"  δ={d:+5g}:"]
        for hs, ctrl in [("retrieval", "none"), ("retrieval", "nonsink"), ("retrieval", "nonsink_punct"),
                         ("retrieval", "output_scale")]:
            sel = res[(res.head_set == hs) & (res.control == ctrl) & (res.experiment == "exp2")]
            if not (sel.delta == d).any():
                continue
            mm = stats.with_baseline(sel, delta=d)
            r = stats.interaction(mm, fam, b=a.b)
            dh = mm[(mm.high_condition == fam) & (mm.condition == fam)].Delta.mean()
            line.append(f"{ctrl}: int {r['estimate']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] Δhigh {dh:+.3f}")
        print("  |  ".join(line))

    if res.head_set.str.startswith("random").any():
        print(f"\n## Retrieval vs random head sets ({fam})")
        for d in sorted(set(res[res.head_set.str.startswith("random")].delta.dropna()) - {0}):
            r = stats.vs_random(res, fam, d, b=a.b)
            print(f"  δ={d:+5g}: retrieval {r['target']:+.3f}, random mean {r['random_mean']:+.3f}, "
                  f"diff {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], rank p {r['p_rank']:.3f} (K={r['n_random']})")
            rr = res[res.head_set.str.startswith("random") & (res.delta.isin([0, d])) & (res.control == "none")]
            mr = stats.with_baseline(rr, delta=d)
            print(f"           mean Δ(high) random {mr[(mr.high_condition == fam) & (mr.condition == fam)].Delta.mean():+.3f}")

    if (res.experiment == "patch").any():
        print("\n## Patching (online)")
        for f in sorted(res.high_condition.unique()):
            r = stats.patch_effect(res, f, b=a.b)
            print(f"  {f}: gap {r['gap']:+.3f} [{r['gap_lo']:+.3f},{r['gap_hi']:+.3f}], gain {r['gain']:+.3f} "
                  f"[{r['gain_lo']:+.3f},{r['gain_hi']:+.3f}], share {r['share']:.3f} [{r['lo']:.3f},{r['hi']:.3f}]")
    if extra is not None and (extra.experiment == "patch_precomputed").any():
        e = extra[extra.experiment == "patch_precomputed"].assign(experiment="patch")
        for f in sorted(res.high_condition.unique()):
            r = stats.patch_effect(pd.concat([res[res.experiment != "patch"], e]), f, b=a.b)
            print(f"  {f} (precomputed): gain {r['gain']:+.3f}, share {r['share']:.3f}")

    if extra is not None and (extra.experiment == "exp2_ratio").any():
        print(f"\n## Fixed-fraction (sink weight × c), {fam}: Δ_interaction")
        mr = stats.with_baseline(extra[extra.experiment == "exp2_ratio"])
        for d, g in mr.groupby("delta"):
            c = g.ratio.iloc[0]
            dh = g[(g.high_condition == fam) & (g.condition == fam)].Delta.mean()
            dl = g[(g.high_condition == fam) & (g.condition == "low")].Delta.mean()
            print(f"  c={c:g}: Δ low {dl:+.3f}, Δ high {dh:+.3f}, interaction {fmt(stats.interaction(g, fam, b=a.b))}")

    if ppl is not None:
        print("\n## Perplexity (δ at all queries)")
        print(ppl.pivot_table(index="delta", columns="head_set", values="ppl").round(3).to_string())

    print("\n## Exp 1: sink score high − low at δ = 0 (retrieval head set)")
    for f in sorted(res.high_condition.unique()):
        for metric in ["sink_score", "sink_mass"]:
            r = stats.exp1_head_set(res, f, metric=metric, b=a.b)
            print(f"  {f} {metric}: {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]")


if __name__ == "__main__":
    main()
