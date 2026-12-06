"""Aggregate the final Exp 2 runs into interventions/results/final_exp2_agg.json (δ sweep, controls, random sets).

    python interventions/aggregate_final.py   (from the repo root)
"""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "analysis"); sys.path.insert(0, "interventions")
import stats
from analyze_pilot import load
out = {}
for model in ["qwen2.5-1.5b", "llama-3.2-1b"]:
    res = load(f"interventions/results/final_exp2_{model}", "results")
    ex = res[res.experiment == "exp2"]
    main = ex[(ex.head_set == "retrieval") & (ex.control == "none")]
    o = out[model] = {"sweep": [], "controls": [], "random": []}
    m = stats.with_baseline(main)
    for fam in ["lex", "sem"]:
        for c in ["low", fam, "nodist"]:
            for d in sorted(main.delta.unique()):
                acc = main[(main.high_condition == fam) & (main.condition == c) & (main.delta == d)]
                row = dict(family=fam, condition=c, delta=d, acc=acc.correct.mean(), sink=acc.sink_mass.mean())
                if d != 0:
                    g = m[(m.high_condition == fam) & (m.condition == c) & (m.delta == d)]
                    r = stats.bootstrap_mean(g.Delta, g.pair_id, b=1000)
                    row.update(dm=r["estimate"], lo=r["lo"], hi=r["hi"])
                else:
                    row.update(dm=0, lo=0, hi=0)
                o["sweep"].append(row)
    # controls + random, lex family, Δ(high) and Δ(low)
    allm = stats.with_baseline(ex)
    for d in [-np.inf, -2.0, 2.0]:
        for (hs, ctl), g in allm[allm.delta == d].groupby(["head_set", "control"]):
            for fam in ["lex", "sem"]:
                gg = g[g.high_condition == fam]
                if gg.empty: continue
                r = stats.interaction(gg, fam, b=1000)
                o["controls" if hs == "retrieval" else "random"].append(dict(
                    head_set=hs, control=ctl, family=fam, delta=d,
                    d_high=gg[gg.condition == fam].Delta.mean(), d_low=gg[gg.condition == "low"].Delta.mean(),
                    inter=r["estimate"], lo=r["lo"], hi=r["hi"]))
json.dump(out, open("interventions/results/final_exp2_agg.json", "w"), allow_nan=True)
print("ok")
