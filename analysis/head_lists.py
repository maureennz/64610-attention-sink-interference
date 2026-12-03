"""Turn the agreed head selection into plain [layer, head] lists that interventions/run.py --heads
accepts, so Exp 1 and Exp 2 use the same heads.

Input: heads/results/<model>/head_scores/scores_low_nodist.json (shared rule, 2026-12-03; `retrieval_heads`)
or the older head_sets.json. Needle list from --needle (retrieval_scores.json) if not in the input.
Writes retrieval.json and needle.json; with --calib-head-stats (heads/runs/<model>/calib_head_stats.parquet)
also sink_rising.json / sink_falling.json: retrieval heads split by the sign of their calib lex sink_rel change.
Random sets: run interventions/heads.py --heads <out>/retrieval.json --n-random 20 (layer-matched).

Usage: python analysis/head_lists.py heads/results/qwen2.5-1.5b/head_scores/scores_low_nodist.json \
    --needle heads/results/qwen2.5-1.5b/retrieval_scores.json --out analysis/head_lists/qwen2.5-1.5b
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("selection")
    p.add_argument("--needle")
    p.add_argument("--out", required=True)
    p.add_argument("--calib-head-stats")
    p.add_argument("--family", default="lex")
    args = p.parse_args()
    obj = json.loads(Path(args.selection).read_text())
    sets = obj["head_sets"] if "head_sets" in obj else {"retrieval": obj["retrieval_heads"]}
    if args.needle:
        sets["needle"] = json.loads(Path(args.needle).read_text())["retrieval_heads"]
    lists = {k: [[h["layer"], h["head"]] for h in sets[k]] for k in ("retrieval", "needle") if k in sets}

    if args.calib_head_stats:
        hs = pd.read_parquet(args.calib_head_stats)
        assert set(hs.split) == {"calib"}, "split must come from calibration prompts only"
        hs = hs.assign(delta=hs.get("delta", 0.0))
        keep = set(map(tuple, lists["retrieval"]))
        hs = hs[[(l, h) in keep for l, h in zip(hs.layer, hs["head"])]]
        t = stats.exp1_per_head(hs, args.family, "sink_rel", b=2000)
        lists["sink_rising"] = [[int(l), int(h)] for l, h, d in zip(t.layer, t["head"], t["diff"]) if d > 0]
        lists["sink_falling"] = [[int(l), int(h)] for l, h, d in zip(t.layer, t["head"], t["diff"]) if d <= 0]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, heads in lists.items():
        (out / f"{name}.json").write_text(json.dumps(sorted(heads)))
        print(f"wrote {out / name}.json: {len(heads)} heads")


if __name__ == "__main__":
    main()
