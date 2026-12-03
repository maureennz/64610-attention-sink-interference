"""Masking test for a candidate retrieval-head set (head-selection step 3).

Zeroes the selected heads' output at the answer position only (attention and all earlier positions
untouched) and measures the drop in retrieval, compared with layer-matched random head sets of the
same size (as in Wu et al.'s masking experiments). Calibration prompts only.

Reported per set: mean change in logit margin and accuracy, on the conditions given (default: low
and nodist, the prompts used to select heads; lex is reported too if present). The candidate set
passes if its margin drop is larger than every random set's (rank p = 1/(K+1)).
--per-head also masks each head on its own.

Usage:
  python interventions/mask_heads.py --model qwen2.5-1.5b --prompts <calib_N8.jsonl> \
      --heads <head file> [--top 22] --n-random 20 [--per-head] --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import util
from heads import layer_matched_random_sets
from hooks import Intervention, build_plans


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--prompts", required=True)
    p.add_argument("--heads", required=True, help="candidate head file (select_heads.py output or a JSON list)")
    p.add_argument("--top", type=int, default=None)
    p.add_argument("--exclude-heads", default=None, help="heads random sets must avoid (default: the candidates)")
    p.add_argument("--n-random", type=int, default=20)
    p.add_argument("--conditions", nargs="+", default=["low", "nodist", "lex"])
    p.add_argument("--per-head", action="store_true")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    import metrics
    rows = [r for r in util.load_prompts(a.prompts) if r["condition"] in a.conditions]
    assert all(r["split"] == "calib" for r in rows), "use calibration prompts"
    assert len({len(r["tokens"]) for r in rows}) == 1
    model = util.load_tl(a.model)
    L, H = model.cfg.n_layers, model.cfg.n_heads
    cand = util.load_heads(a.heads, top=a.top)
    exclude = util.load_heads(a.exclude_heads) if a.exclude_heads else cand
    rand = layer_matched_random_sets(cand, L, H, a.n_random, exclude, a.seed)
    sets = {"candidate": cand, **{f"random_{k}": s for k, s in enumerate(rand)}}
    if a.per_head:
        sets.update({f"head_L{l}H{h}": [(l, h)] for l, h in cand})
    sink = rows[0]["sink_positions"]
    batches = [list(range(i, min(i + a.batch, len(rows)))) for i in range(0, len(rows), a.batch)]

    def run(head_list):
        out = []
        for idx in batches:
            tokens = torch.tensor([rows[i]["tokens"] for i in idx], device=model.cfg.device)
            plans = build_plans(head_list, torch.tensor([sink] * len(idx)), 0.0, mode="zero_output") if head_list else {}
            iv = Intervention(plans=plans, n_heads=H, record=False)
            with torch.inference_mode():
                logits = model.run_with_hooks(tokens, fwd_hooks=iv.tl_hooks(L))[:, -1].float().cpu()
            for j, i in enumerate(idx):
                r = rows[i]
                m = metrics.output_metrics(logits[j], r["target_value_id"], r["distractor_value_ids"])
                out.append({"pair_id": r["pair_id"], "condition": r["condition"],
                            "margin": m["logit_margin"], "correct": m["correct"]})
        return pd.DataFrame(out)

    base = run([])
    recs = []
    for name, hl in sets.items():
        d = run(hl)
        d["d_margin"] = d.margin - base.margin
        d["d_correct"] = d.correct.astype(float) - base.correct.astype(float)
        for cond, g in [("all selection conditions", d[d.condition.isin(["low", "nodist"])])] + \
                       [(c, d[d.condition == c]) for c in a.conditions]:
            if len(g):
                recs.append({"set": name, "n_heads": len(hl), "conditions": cond,
                             "d_margin": g.d_margin.mean(), "d_acc": g.d_correct.mean()})
        print(f"{name:14s} ({len(hl):2d} heads): Δmargin low+nodist "
              f"{d[d.condition.isin(['low', 'nodist'])].d_margin.mean():+.3f}", flush=True)
    res = pd.DataFrame(recs)
    sel = res[res.conditions == "all selection conditions"].set_index("set")
    cand_drop = sel.loc["candidate", "d_margin"]
    rand_drops = sel.loc[[s for s in sel.index if s.startswith("random_")], "d_margin"].to_numpy()
    p_rank = (1 + (rand_drops <= cand_drop).sum()) / (1 + len(rand_drops))
    summary = {"candidate_d_margin": float(cand_drop), "random_d_margin_mean": float(rand_drops.mean()),
               "random_d_margin_min": float(rand_drops.min()), "n_random": len(rand_drops), "p_rank": float(p_rank),
               "passes": bool((rand_drops > cand_drop).all()), "candidate_heads": cand,
               "baseline": base.groupby("condition").agg(margin=("margin", "mean"), acc=("correct", "mean")).round(3).to_dict()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "masking.csv", index=False)
    (out / "masking_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "candidate_heads"}, indent=1, default=str))
    if a.per_head:
        ph = sel[[s.startswith("head_") for s in sel.index]].sort_values("d_margin")
        print("per-head Δmargin (low+nodist):\n" + ph[["d_margin", "d_acc"]].round(3).to_string())


if __name__ == "__main__":
    main()
