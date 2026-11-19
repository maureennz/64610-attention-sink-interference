"""Diagnostic: which record does a head attend to at the answer position, and why? (NOTES.md 2026-11-19)

Tests whether heads that score high on single-needle NIAH but low on our prompts (e.g. L14H3) select
a record by *position* or *template* rather than by *key*. For each head, over correctly answered
calibration prompts, it reports where the top-1 attention lands, as a record slot:
  p_target        top-1 on the target value token (= select_heads score)
  p_last/p_first  top-1 on the last / first record's value (recency / primacy)
  p_nearest       top-1 on the record nearest the question among non-targets
  key_selectivity attention on target value / mean attention on a distractor value
                  (≈ 1 if the head ignores which key was asked; ≫ 1 if it matches the key)
  slot_corr       Spearman correlation between record slot and its attention weight
                  (> 0: prefers later records, < 0: earlier), mean over prompts
Chance level for p_target is 1/N.

Usage: python interventions/diag_heads.py --model qwen2.5-1.5b --dev 30 --heads 14,3 27,0 19,3 ...
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import util
from hooks import Intervention


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--prompts")
    p.add_argument("--dev", type=int, default=0)
    p.add_argument("--dev-n-records", type=int, default=16)
    p.add_argument("--heads", nargs="+", required=True, help="layer,head pairs, e.g. 14,3 19,3")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    heads = [tuple(int(x) for x in h.split(",")) for h in args.heads]
    if args.dev:
        rows, _ = util.dev_prompts(args.model, args.dev_n_records, pairs=args.dev, split="calib")
    else:
        rows = util.load_prompts(args.prompts)
    rows = [r for r in rows if r["condition"] in ("low", "lex", "sem")]
    import metrics
    model = util.load_tl(args.model)
    L, H = model.cfg.n_layers, model.cfg.n_heads
    layers = sorted({l for l, _ in heads})

    recs = []
    for k in range(0, len(rows), args.batch):
        idx = list(range(k, min(k + args.batch, len(rows))))
        iv = Intervention(n_heads=H, record_layers=layers)
        tokens = torch.tensor([rows[i]["tokens"] for i in idx], device=model.cfg.device)
        with torch.inference_mode():
            logits = model.run_with_hooks(tokens, fwd_hooks=iv.tl_hooks(L))[:, -1].float().cpu()
        w = torch.softmax(iv.answer_scores(heads), -1).numpy()  # [b, nh, S]
        for j, i in enumerate(idx):
            r = rows[i]
            if not metrics.output_metrics(logits[j], r["target_value_id"], r["distractor_value_ids"])["correct"]:
                continue
            vp = np.array(r["value_positions"])
            t = r["target_slot"]
            n = len(vp)
            for hi, (l, h) in enumerate(heads):
                ww = w[j, hi]
                top = int(ww.argmax())
                slot = int(np.where(vp == top)[0][0]) if top in vp else -1
                others = [s for s in range(n) if s != t]
                vw = ww[vp]
                recs.append({"layer": l, "head": h, "condition": r["condition"], "N": n, "target_slot": t,
                             "top_slot": slot, "target": slot == t, "last": slot == n - 1, "first": slot == 0,
                             "nearest_nontarget": slot == max(others),
                             "key_selectivity": float(vw[t] / max(vw[others].mean(), 1e-9)),
                             "slot_corr": spearman(np.arange(n), vw)})

    import pandas as pd
    df = pd.DataFrame(recs)
    out = []
    for (l, h), g in df.groupby(["layer", "head"], sort=False):
        on_record = g[g.top_slot >= 0]
        row = {"head": f"L{l}H{h}", "n": len(g), "p_target": g.target.mean(), "p_on_some_record": len(on_record) / len(g),
               "p_last": g["last"].mean(), "p_first": g["first"].mean(),
               "p_nearest_nontarget": (g.nearest_nontarget & ~g.target).mean(),
               "key_selectivity_median": g.key_selectivity.median(), "slot_corr_mean": g.slot_corr.mean(),
               "chance": float((1 / g.N).mean()),
               **{f"p_target_{c}": g[g.condition == c].target.mean() for c in ("low", "lex", "sem")}}
        out.append(row)
    res = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    path = Path(args.out or util.ROOT / "interventions" / "head_sets" / f"{args.model}_diag_heads.json")
    path.write_text(res.to_json(orient="records", indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
