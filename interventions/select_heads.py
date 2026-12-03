"""Retrieval-head candidates scored on our own calibration prompts (PLAN.md §2).

Wu et al.'s retrieval score adapted to single-token values, as in the team plan: for each head, the
fraction of correctly answered calibration prompts where the head's top-1 attention at the answer
position lands on the target value token. Wu et al. define the score on single-needle NIAH with no
distractors; here the prompts have N competing records, so a head must find the *right* record.

Also reported per head (to explain why NIAH heads fail here, cf. Maureen's pilot):
  argmax_sink        share of those prompts where top-1 attention is on the sink
  argmax_distractor  ... on another record's value token
  attn_target        mean attention weight on the target value token
  sink_mass          mean attention weight on the sink
  <metric>_<condition>  score / argmax_sink / argmax_distractor / sink_mass within low, lex, sem
                     (printed as target/sink/distractor shares per condition)

Calibration prompts only (never eval). Output is readable by run.py --heads:
  {"retrieval_heads": [...score ≥ threshold...], "top_50": [...], "scores": [[...]], "per_head": [...]}

Usage:
  python interventions/select_heads.py --model qwen2.5-1.5b --prompts data/prompts/qwen2.5-1.5b/calib_N32.jsonl
  python interventions/select_heads.py --model qwen2.5-1.5b --dev 30 --dev-n-records 16   # generated calib prompts
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import util
from hooks import Intervention

CONDITIONS = ["low", "lex", "sem"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--prompts", help="calibration JSONL from data/generate.py")
    p.add_argument("--dev", type=int, default=0, help="instead: generate this many calib pairs per family")
    p.add_argument("--dev-n-records", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=["low", "lex", "sem", "nodist"],
                   help="conditions used to score heads (e.g. low nodist, to avoid selecting on interference)")
    p.add_argument("--half", type=int, choices=[0, 1], default=None,
                   help="keep one random half of the pairs (split-half stability check)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if args.dev:
        rows, tok = util.dev_prompts(args.model, args.dev_n_records, pairs=args.dev, split="calib")
    else:
        from generate import load_tokenizer
        rows, tok = util.load_prompts(args.prompts), load_tokenizer(args.model)
    assert all(r["split"] == "calib" for r in rows), "head selection must use calibration prompts only"
    conds = list(args.conditions)
    rows = [r for r in rows if r["condition"] in conds]
    if args.half is not None:
        import random
        ids = sorted({r["pair_id"] for r in rows})
        random.Random(args.seed).shuffle(ids)
        keep = set(ids[args.half::2])
        rows = [r for r in rows if r["pair_id"] in keep]
    assert len({len(r["tokens"]) for r in rows}) == 1

    import metrics
    model = util.load_tl(args.model)
    L, H = model.cfg.n_layers, model.cfg.n_heads
    sink = rows[0]["sink_positions"]

    n = len(rows)
    correct = np.zeros(n, bool)
    top = np.zeros((n, L, H), int)          # argmax key position per head
    w_target = np.zeros((n, L, H))
    w_sink = np.zeros((n, L, H))
    for k in range(0, n, args.batch):
        idx = list(range(k, min(k + args.batch, n)))
        iv = Intervention(n_heads=H)
        tokens = torch.tensor([rows[i]["tokens"] for i in idx], device=model.cfg.device)
        with torch.inference_mode():
            logits = model.run_with_hooks(tokens, fwd_hooks=iv.tl_hooks(L))[:, -1].float().cpu()
        s = torch.stack([iv.recorded[l] for l in range(L)], 1)  # [b, L, H, S]
        w = torch.softmax(s, -1)
        for j, i in enumerate(idx):
            r = rows[i]
            correct[i] = metrics.output_metrics(logits[j], r["target_value_id"], r["distractor_value_ids"])["correct"]
            top[i] = s[j].argmax(-1).numpy()
            w_target[i] = w[j, :, :, r["value_positions"][r["target_slot"]]].numpy()
            w_sink[i] = w[j][..., sink].sum(-1).numpy()
        print(f"{idx[-1] + 1}/{n} prompts", flush=True)

    tgt = np.array([r["value_positions"][r["target_slot"]] for r in rows])
    dis = [set(v for t, v in enumerate(r["value_positions"]) if t != r["target_slot"]) for r in rows]
    on_target = top == tgt[:, None, None]
    on_sink = np.isin(top, sink)
    on_dis = np.array([np.isin(top[i], list(dis[i])) for i in range(n)])
    cond = np.array([r["condition"] for r in rows])

    def frac(mask, sel):
        sel = sel & correct
        return mask[sel].mean(0) if sel.any() else np.full((L, H), np.nan)

    allc = np.ones(n, bool)
    score = frac(on_target, allc)
    per_head = []
    for l in range(L):
        for h in range(H):
            per_head.append({"layer": l, "head": h, "score": round(float(score[l, h]), 4),
                             "argmax_sink": round(float(frac(on_sink, allc)[l, h]), 4),
                             "argmax_distractor": round(float(frac(on_dis, allc)[l, h]), 4),
                             "attn_target": round(float(w_target[correct][:, l, h].mean()), 4),
                             "sink_mass": round(float(w_sink[correct][:, l, h].mean()), 4),
                             **{f"{name}_{c}": round(float(frac(mask, cond == c)[l, h]), 4)
                                for c in conds if (cond == c).any()
                                for name, mask in (("score", on_target), ("argmax_sink", on_sink),
                                                   ("argmax_distractor", on_dis))},
                             **{f"sink_mass_{c}": round(float(w_sink[correct & (cond == c)][:, l, h].mean()), 4)
                                for c in conds if (correct & (cond == c)).any()}})
    ranked = sorted(per_head, key=lambda d: -d["score"])
    out = {"model": args.model, "source": args.prompts or f"dev calib prompts ({args.dev} pairs/family, "
                                                         f"N={args.dev_n_records})",
           "method": "fraction of correctly answered calib prompts where the head's top-1 attention at the "
                     "answer position is the target value token (Wu et al. adapted to single-token values)",
           "threshold": args.threshold, "conditions": conds, "half": args.half, "seed": args.seed, "n_prompts": n, "accuracy": float(correct.mean()),
           "accuracy_by_condition": {c: float(correct[cond == c].mean()) for c in conds if (cond == c).any()},
           "retrieval_heads": [{"layer": d["layer"], "head": d["head"], "score": d["score"]}
                               for d in ranked if d["score"] >= args.threshold],
           "top_50": [{"layer": d["layer"], "head": d["head"], "score": d["score"]} for d in ranked[:50]],
           "scores": np.round(score, 4).tolist(), "per_head": ranked}

    # how the NIAH list fares on these prompts
    niah = util.load_heads(args.model)
    by = {(d["layer"], d["head"]): d for d in per_head}
    out["niah_heads_here"] = [{"layer": l, "head": h, **{k: by[(l, h)][k] for k in
                               ("score", "argmax_sink", "argmax_distractor", "attn_target")}} for l, h in niah]
    out["overlap_with_niah"] = len({(d["layer"], d["head"]) for d in out["retrieval_heads"]} & set(niah))

    path = Path(args.out or util.ROOT / "interventions" / "head_sets" / f"{args.model}_calib_retrieval.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"accuracy {out['accuracy']:.3f} {out['accuracy_by_condition']}")
    print(f"{len(out['retrieval_heads'])} heads ≥ {args.threshold}; {out['overlap_with_niah']} also in the NIAH list")
    for d in ranked[:20]:
        print(f"  L{d['layer']}H{d['head']}: score {d['score']:.3f}  sink {d['argmax_sink']:.2f}  "
              f"distractor {d['argmax_distractor']:.2f}  attn_target {d['attn_target']:.3f}  "
              + "  ".join(f"{c} {d.get('score_' + c, float('nan')):.2f}/{d.get('argmax_sink_' + c, float('nan')):.2f}"
                          f"/{d.get('argmax_distractor_' + c, float('nan')):.2f}" for c in conds))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
