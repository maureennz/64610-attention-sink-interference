"""Final Exp 2 robustness: raw / margin-matched / baseline-adjusted / log-odds / accuracy interactions.

    python interventions/analyze_robust.py   (from the repo root; reads interventions/results/final_exp2_<model>)
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "analysis"); sys.path.insert(0, "interventions")
import stats
from analyze_pilot import load
B = 1000
def f(r): return f"{r['estimate']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}]"
for model in ["qwen2.5-1.5b", "llama-3.2-1b"]:
    res = load(f"interventions/results/final_exp2_{model}", "results")
    main = res[(res.head_set == "retrieval") & (res.control == "none") & (res.experiment == "exp2")]
    for fam in ["lex", "sem"]:
        print(f"\n### {model} {fam}: raw | matched | adjusted (margin) | raw logodds | Δacc high, Δacc low, acc interaction")
        mm = stats.with_baseline(main, "logit_margin")
        ml = stats.with_baseline(main, "logodds_target")
        mc = stats.with_baseline(main.assign(correct=main.correct.astype(float)), "correct")
        for d in sorted(mm.delta.unique()):
            g, gl, gc = mm[mm.delta == d], ml[ml.delta == d], mc[mc.delta == d]
            gc = gc[gc.high_condition == fam]
            acc = stats.interaction(gc, fam, b=B)
            dh = gc[gc.condition == fam].Delta.mean(); dl = gc[gc.condition == "low"].Delta.mean()
            print(f"  δ={d:+5g}: {f(stats.interaction(g[g.high_condition==fam], fam, b=B))} | "
                  f"{f(stats.matched_interaction(g, fam, b=B))} | {f(stats.adjusted_interaction(g, fam, b=B))} | "
                  f"{f(stats.interaction(gl[gl.high_condition==fam], fam, b=B))} | {dh:+.3f} {dl:+.3f} {f(acc)}")
