"""Summary of the distractor positive control, seed-1 replication and N = 16 runs (dirs are pooled).

    python interventions/analyze_controls.py <label> <dir> [<dir> ...]   (from the repo root)
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "analysis"); sys.path.insert(0, "interventions")
import stats
from analyze_pilot import load
B = 1000
label, dirs = sys.argv[1], sys.argv[2:]
res = pd.concat([load(d, "results") for d in dirs], ignore_index=True)
res = res[res.experiment == "exp2"]
f = lambda r: f"{r['estimate']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}]"
for model, rm in res.groupby("model"):
    print(f"\n######## {label} {model}: {rm.pair_id.nunique()} pairs, controls {sorted(rm.control.unique())}")
    base = rm[(rm.delta == 0) & (rm.head_set == "retrieval") & (rm.control == "none")]
    print(base.groupby(["high_condition", "condition"]).agg(n=("correct", "size"), acc=("correct", "mean"),
          margin=("logit_margin", "mean"), sink=("sink_mass", "mean"), distr=("attn_distractors", "mean")).round(3).to_string())
    for ctl in [c for c in ["none", "distractor", "output_scale"] if c in set(rm.control)]:
        sub = rm[(rm.head_set == "retrieval") & (rm.control == ctl)]
        if not (sub.delta != 0).any():
            continue
        m = stats.with_baseline(sub)
        for fam in sorted(set(sub.high_condition)):
            gap = stats.interference_gap(rm[rm.head_set == "retrieval"], fam)
            print(f"\n  [{ctl}] {fam}: gap {gap:.2f}; δ: Δlow / Δhigh / Δnodist | raw | adjusted (v10 v20) | acc low→ high→")
            for d in sorted(m.delta.unique()):
                g = m[(m.delta == d) & (m.high_condition == fam)]
                dl, dh, dn = (g[g.condition == c].Delta.mean() for c in ["low", fam, "nodist"])
                raw = stats.interaction(g, fam, b=B)
                s = f"    δ={d:+5g}: {dl:+.2f} / {dh:+.2f} / {dn:+.2f} | {f(raw)}"
                if d in (-np.inf, -2, 2, 4):
                    adj = stats.adjusted_interaction(g, fam, b=B)
                    s += f" | {f(adj)} ({stats.verdict(adj, .1*gap)[:5]} {stats.verdict(adj, .2*gap)[:5]})"
                a = sub[(sub.delta == d) & (sub.high_condition == fam)].groupby("condition").correct.mean()
                s += f" | acc {a.get('low', np.nan):.3f} {a.get(fam, np.nan):.3f}"
                print(s, flush=True)
