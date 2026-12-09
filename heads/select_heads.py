"""Choose the Exp 1 / Exp 2 head sets from CALIBRATION prompts only (never eval).

Reads heads/runs/<model>/calib_head_stats.parquet (from exp1_capture.py) and writes
heads/results/<model>/head_sets.json with:

  retrieval   main set. Task copy score = fraction of correctly answered calib `low` + `nodist`
              prompts on which the head's strongest key is the target value token (Wu et al.'s
              copy-paste criterion for one single-token answer). Kept if score >= --threshold.
              Hard (lex/sem) prompts are deliberately not used, so selection cannot depend on how
              a head behaves under interference, which is what Exp 1 measures.
  needle      the Wu et al. needle-in-a-haystack list (retrieval_scores.json, score >= 0.1),
              kept as a secondary set to show the two definitions differ.
  random_k    --n-random sets of the same size as `retrieval`, drawn uniformly from all other heads.
  types       EXPLORATORY label for each `retrieval` head: "sink-rising" / "sink-falling" by the sign of its
              paired (lex - low) sink_rel change on calib lex pairs; fixed here, tested on eval. The planned
              labels (sink-parking / distractor-captured) are kept in type_evidence.
  --from-scores  use the agreed team list from interventions/select_heads.py instead of recomputing it.

With --heads-file, `retrieval` is read from that JSON (a {"heads": [{layer, head}, ...]} list, e.g.
interventions/head_sets/<model>_final.json, the team's final set) instead of being selected here;
`random_k` and `types` are then built from that list. The copy scores are still reported.

Usage: python heads/select_heads.py --model qwen2.5-1.5b
       python heads/select_heads.py --model qwen2.5-1.5b --heads-file interventions/head_sets/qwen2.5-1.5b_final.json
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def paired_diff(df, metric):
    """Per head: mean over pairs of metric(high) - metric(low), pooling lex and sem pairs."""
    sub = df[df.condition.isin(["low", "lex", "sem"])].copy()
    sub["side"] = (sub.condition != "low").map({True: "high", False: "low"})
    w = sub.pivot_table(index=["layer", "head", "pair_id"], columns="side", values=metric).dropna()
    return (w["high"] - w["low"]).groupby(["layer", "head"]).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--n-random", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--from-scores", help="take the head list from an interventions/select_heads.py output "
                                         "(e.g. results/<model>/head_scores/scores_low_nodist.json)")
    p.add_argument("--heads-file", default=None,
                   help="use this fixed retrieval set (JSON with a 'heads' list) instead of selecting one")
    args = p.parse_args()

    hs = pd.read_parquet(ROOT / "runs" / args.model / "calib_head_stats.parquet")
    assert set(hs.split) == {"calib"}, "head selection must use calibration prompts only"
    n_layers, n_heads = hs.layer.max() + 1, hs["head"].max() + 1

    easy = hs[hs.condition.isin(["low", "nodist"]) & hs.correct]
    score = (easy.top_region == "target").groupby([easy.layer, easy["head"]]).mean()
    n_easy = easy.drop_duplicates(["pair_id", "condition"]).shape[0]
    ranked = score.sort_values(ascending=False)
    rule = f"task copy score >= {args.threshold} on correctly answered calib low+nodist prompts"
    if args.heads_file:
        path = Path(args.heads_file)
        if not path.exists():  # also accept paths relative to the repo root
            path = ROOT.parent / args.heads_file
        fixed = json.loads(path.read_text())
        retrieval = sorted((int(h["layer"]), int(h["head"])) for h in fixed["heads"])
        rule = f"fixed set from {args.heads_file}: {fixed.get('rule', 'no rule recorded')}"
    elif args.from_scores:
        # Earlier team list: interventions/select_heads.py --conditions low nodist (same score, its own pass)
        src = json.loads(Path(args.from_scores).read_text())
        retrieval = sorted((d["layer"], d["head"]) for d in src["retrieval_heads"])
        rule = f"{src['method']} on {src['source']}, conditions low+nodist, score > {src['threshold']}"
    else:
        retrieval = sorted((int(l), int(h)) for (l, h), s in ranked.items() if s >= args.threshold)
    if not retrieval:
        raise SystemExit(f"no head reaches copy score {args.threshold}; top 5: {ranked.head().to_dict()}")

    # Planned labels (sink weight rise vs distractor-attention rise, lex+sem calib pairs). On the final
    # prompts they put every head in one group, so they are kept only as evidence.
    d_sink, d_dist = paired_diff(hs, "sink_mass"), paired_diff(hs, "attn_distractors")
    planned = {f"L{l}H{h}": "sink-parking" if d_sink[(l, h)] > d_dist[(l, h)] else "distractor-captured"
               for l, h in retrieval}
    # Exploratory labels used for the type split (proposed after the first eval run): sign of the
    # head's sink_rel change on calib LEX pairs. Calib only, tested on eval.
    lex = hs[hs.high_condition == "lex"]
    d_rel = paired_diff(lex, "sink_rel")
    types = {f"L{l}H{h}": "sink-rising" if d_rel[(l, h)] > 0 else "sink-falling" for l, h in retrieval}

    needle = json.loads((ROOT / "results" / args.model / "retrieval_scores.json").read_text())
    needle = sorted((h["layer"], h["head"]) for h in needle["retrieval_heads"])

    rng = random.Random(args.seed)
    pool = [(l, h) for l in range(n_layers) for h in range(n_heads) if (l, h) not in set(retrieval)]
    randoms = {f"random_{k}": sorted(rng.sample(pool, len(retrieval))) for k in range(args.n_random)}

    def as_list(heads):
        return [{"layer": l, "head": h} for l, h in heads]

    out = {
        "model": args.model,
        "rule": rule,
        "n_easy_prompts": int(n_easy),
        "head_sets": {"retrieval": as_list(retrieval), "needle": as_list(needle),
                      **{k: as_list(v) for k, v in randoms.items()}},
        "types": types,
        "types_rule": "EXPLORATORY: sign of mean paired (lex - low) sink_rel on calib lex pairs",
        "type_evidence": {f"L{l}H{h}": {"d_sink_rel_lex": round(float(d_rel[(l, h)]), 4),
                                        "d_sink_mass": round(float(d_sink[(l, h)]), 4),
                                        "d_attn_distractors": round(float(d_dist[(l, h)]), 4),
                                        "planned_type": planned[f"L{l}H{h}"]}
                          for l, h in retrieval},
        "task_copy_score_top30": [{"layer": int(l), "head": int(h), "score": round(float(s), 3)}
                                  for (l, h), s in ranked.head(30).items()],
        "needle_heads_below_0.1_task_score": int(sum(score.get(x, 0) < 0.1 for x in needle)),
    }
    path = ROOT / "results" / args.model / "head_sets.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}: {len(retrieval)} retrieval heads {[f'L{l}H{h}' for l, h in retrieval]}")
    print(f"types: {types}")


if __name__ == "__main__":
    main()
