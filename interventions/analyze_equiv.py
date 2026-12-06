"""Equivalence (TOST, 90% CI inside ±SESOI) for the similarity interaction. SESOI = 10/20% of the interference gap.
usage (repo root): python interventions/analyze_equiv.py <results dir> [<results dir> ...] (dirs are pooled; pair_ids must not collide)"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "analysis"); sys.path.insert(0, "interventions")
import stats
from analyze_pilot import load
B = 2000
res = pd.concat([load(d, "results") for d in sys.argv[1:]], ignore_index=True)
for model, rm in res.groupby("model"):
    main = rm[(rm.head_set == "retrieval") & (rm.control == "none") & (rm.experiment == "exp2")]
    m = stats.with_baseline(main)
    for fam in sorted(set(main.high_condition)):
        gap = stats.interference_gap(main, fam)
        print(f"\n### {model} {fam}: interference gap {gap:.2f} logits; SESOI 10% = {0.1*gap:.2f}, 20% = {0.2*gap:.2f}")
        print("  δ      | raw                        | adjusted                    v10  v20 | matched                     v10  v20")
        for d in sorted(m.delta.unique()):
            g = m[(m.delta == d) & (m.high_condition == fam)]
            out = []
            for fn in (stats.interaction, stats.adjusted_interaction, stats.matched_interaction):
                r = fn(g, fam, b=B)
                s = f"{r['estimate']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}]"
                if fn is not stats.interaction:
                    s += f"  {stats.verdict(r, 0.1*gap)[:5]} {stats.verdict(r, 0.2*gap)[:5]}"
                out.append(s)
            print(f"  {d:+6g} | " + " | ".join(out))
