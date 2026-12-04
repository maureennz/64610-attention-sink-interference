"""Head sets for the interventions (PLAN.md §2, §3.1).

Random control sets copy the target set's per-layer head counts (layer-matched, as in Wu et al.'s
random-head ablations) and are drawn from heads outside an exclusion list (by default every NIAH
head with retrieval score ≥ 0.1, not just the ones in the target set).

Usage: python interventions/heads.py --model qwen2.5-1.5b --heads <file|model> [--top 16] --n-random 20
"""
import argparse
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import util


def layer_matched_random_sets(target, n_layers, n_heads, n_sets, exclude=(), seed=0, match="nearest"):
    """n_sets lists of (layer, head), each with the same per-layer counts as `target`.

    match="exact": every head comes from the same layer as the target head it replaces (raises if a
    layer has too few eligible heads). match="nearest": same layer when possible, otherwise the
    nearest layer (ties broken randomly) that still has eligible heads. In Qwen2.5-1.5B, layer 27
    holds 10 of the 12 NIAH heads, so exact matching is impossible for large target sets.
    """
    rng = random.Random(seed)
    banned = set(map(tuple, exclude)) | set(map(tuple, target))
    counts = Counter(l for l, _ in target)
    if match == "exact":
        pools = {l: [h for h in range(n_heads) if (l, h) not in banned] for l in counts}
        short = {l: (c, len(pools[l])) for l, c in counts.items() if len(pools[l]) < c}
        if short:
            raise ValueError(f"not enough non-excluded heads in layer(s) {short} (needed, available)")
    sets = []
    for _ in range(n_sets):
        free = {l: [h for h in range(n_heads) if (l, h) not in banned] for l in range(n_layers)}
        chosen = []
        for l in sorted(counts, key=lambda l: len(free[l]) - counts[l]):  # tightest layers first
            for _ in range(counts[l]):
                cand = [m for m in range(n_layers) if free[m]]
                best = min(abs(m - l) for m in cand)
                m = rng.choice([m for m in cand if abs(m - l) == best])
                h = free[m].pop(rng.randrange(len(free[m])))
                chosen.append((m, h))
        sets.append(sorted(chosen))
    return sets


def exact_layer_fraction(target, sets):
    """Share of random heads that sit in the same layer as a target head (multiset match)."""
    want = Counter(l for l, _ in target)
    fr = [sum(min(c, Counter(l for l, _ in s)[l]) for l, c in want.items()) / len(target) for s in sets]
    return sum(fr) / len(fr)


def overlap_stats(sets):
    """Mean and max Jaccard overlap between pairs of sets (reported, PLAN §3.1)."""
    js = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in combinations(sets, 2)]
    return {"mean_jaccard": sum(js) / len(js), "max_jaccard": max(js)} if js else {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--heads", default=None, help="target head file (default: the model's NIAH list)")
    p.add_argument("--top", type=int, default=None)
    p.add_argument("--n-random", type=int, default=20)
    p.add_argument("--n-layers", type=int, default=28)
    p.add_argument("--n-heads", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--match", default="nearest", choices=["nearest", "exact"])
    p.add_argument("--out", default=None)
    args = p.parse_args()

    target = util.load_heads(args.heads or args.model, top=args.top)
    exclude = util.load_heads(args.model)  # all NIAH heads ≥ threshold
    sets = layer_matched_random_sets(target, args.n_layers, args.n_heads, args.n_random, exclude, args.seed,
                                     args.match)
    out = {"model": args.model, "target": target, "exclude": exclude, "seed": args.seed, "match": args.match,
           "random": {f"random_{k}": s for k, s in enumerate(sets)}, "overlap": overlap_stats(sets),
           "exact_layer_fraction": exact_layer_fraction(target, sets)}
    path = Path(args.out or util.ROOT / "interventions" / "head_sets" / f"{args.model}_top{args.top or 'all'}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}: target {len(target)} heads, {len(sets)} random sets, overlap {out['overlap']}")


if __name__ == "__main__":
    main()
