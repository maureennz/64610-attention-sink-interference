"""Small local pilot of Exp 1, the δ sweep, patching and perplexity with plain HF.

A stand-in for the real runner (Person D) so the analysis can be tried on real model outputs;
delete once real runs exist. δ is added to the sink's pre-softmax score of the chosen heads at the
answer position only (all positions for perplexity).

Usage: python analysis/pilot.py --out analysis/pilot_out --pairs 12 --n-records 24
"""
import argparse
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent

PLAN = {}      # layer -> (head index LongTensor, δ tensor [batch, heads])
CAPTURE = {}   # layer -> [batch, all heads, seq] fp32 answer-position scores, after δ
SINKS = [0]
ALL_POSITIONS = False


def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Eager attention with δ on the sink score and capture of the answer-position scores."""
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv

    k = repeat_kv(key, module.num_key_value_groups)
    v = repeat_kv(value, module.num_key_value_groups)
    w = torch.matmul(query, k.transpose(2, 3)) * scaling
    if attention_mask is not None:
        w = w + attention_mask[:, :, :, : k.shape[-2]]
    last = torch.matmul(query[:, :, -1:].float(), k.float().transpose(2, 3))[:, :, 0] * scaling
    plan = PLAN.get(module.layer_idx)
    if plan is not None:
        heads, delta = plan[0].to(w.device), plan[1].to(w.device)
        for s in SINKS:
            if ALL_POSITIONS:
                # queries at or before the sink can see nothing else, so leave them alone
                w[:, heads, s + 1:, s] += delta[..., None].to(w.dtype)
            else:
                w[:, heads, -1, s] += delta.to(w.dtype)
            last[:, heads, s] += delta.float()
    last = last.cpu()
    CAPTURE[module.layer_idx] = last.cpu()
    p = torch.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(p, v).transpose(1, 2).contiguous(), p


def install():
    import transformers.models.llama.modeling_llama as lm
    import transformers.models.qwen2.modeling_qwen2 as qm

    qm.eager_attention_forward = attention
    lm.eager_attention_forward = attention


def set_plan(head_list, delta, batch):
    """head_list: [(layer, head)]; delta: scalar or [batch, len(head_list)] array."""
    PLAN.clear()
    if not head_list:
        return
    d = torch.as_tensor(delta, dtype=torch.float32)
    d = d.expand(batch, len(head_list)) if d.ndim == 0 else d
    by_layer = {}
    for j, (layer, head) in enumerate(head_list):
        by_layer.setdefault(layer, []).append((head, j))
    for layer, items in by_layer.items():
        PLAN[layer] = (torch.tensor([h for h, _ in items]), d[:, [j for _, j in items]])


def _load_prompt_code():
    try:
        import transformer_lens  # noqa: F401
    except ImportError:  # heads/common.py imports it at module level; nothing here uses it
        import types
        tl = types.ModuleType("transformer_lens")
        tl.model_bridge = types.ModuleType("transformer_lens.model_bridge")
        tl.model_bridge.TransformerBridge = None
        sys.modules["transformer_lens"] = tl
        sys.modules["transformer_lens.model_bridge"] = tl.model_bridge
    sys.path[:0] = [str(ROOT / "data"), str(ROOT / "analysis"), str(ROOT / "heads")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--out", default=str(ROOT / "analysis" / "pilot_out"))
    p.add_argument("--pairs", type=int, default=12, help="pairs per family")
    p.add_argument("--n-records", type=int, default=24)
    p.add_argument("--deltas", type=lambda x: -np.inf if x == "neginf" else float(x), nargs="+",
                   default=[-np.inf, -4, -2, -1, 1, 2], help="nonzero δs; write −∞ as neginf")
    p.add_argument("--n-random", type=int, default=2)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--ppl-chunks", type=int, default=8)
    p.add_argument("--ppl-len", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    _load_prompt_code()
    from common import MODELS
    from generate import Filler, PromptGenerator, Vocabulary, load_sink_positions, load_tokenizer
    from common import load_filler_sentences
    import json
    import metrics
    import perplexity
    from transformers import AutoModelForCausalLM

    install()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.model)
    gen = PromptGenerator(args.model, tok, Vocabulary(ROOT / "data/vocab.json", [tok]),
                          Filler(tok, load_filler_sentences()), load_sink_positions(args.model),
                          seed=args.seed, revision=MODELS[args.model][1])
    rows = gen.generate("calib", args.n_records, args.pairs)
    SINKS[:] = rows[0]["sink_positions"]
    assert len(SINKS) == 1, "patching below assumes one sink position"
    plen = metrics.prefix_len(tok)
    masks = [metrics.region_masks(r, metrics.punct_positions(r["tokens"], tok), plen) for r in rows]

    hf_name, rev = MODELS[args.model]
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(hf_name, revision=rev, torch_dtype=dtype,
                                                 attn_implementation="eager").to(device).eval()
    n_layers, n_heads = model.config.num_hidden_layers, model.config.num_attention_heads

    scores = json.loads((ROOT / "heads/results" / args.model / "retrieval_scores.json").read_text())
    retrieval = [(h["layer"], h["head"]) for h in scores["retrieval_heads"]]
    rng = random.Random(args.seed)
    pool = [(l, h) for l in range(n_layers) for h in range(n_heads) if (l, h) not in set(retrieval)]
    head_sets = {"retrieval": retrieval,
                 **{f"random_{k}": sorted(rng.sample(pool, len(retrieval))) for k in range(args.n_random)}}

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip() + "-pilot"
    stamp = datetime.now(timezone.utc).isoformat()
    ident = ["model", "pair_id", "condition", "high_condition", "split", "target_slot", "N"]

    def forward(idx, head_list, delta):
        set_plan(head_list, delta, len(idx))
        tokens = torch.tensor([rows[i]["tokens"] for i in idx], device=device)
        with torch.inference_mode():
            logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
        cap = torch.stack([CAPTURE[l] for l in range(n_layers)], 1)  # [batch, layers, heads, seq]
        return logits, cap

    results, head_stats = [], []
    sink_w = {}  # row index -> [retrieval heads] sink weight at δ=0

    def record(i, logits, cap, experiment, head_set, delta):
        r = rows[i]
        sel = head_sets[head_set]
        s = cap[[l for l, _ in sel], [h for _, h in sel]]  # [heads, seq]
        avg, per_head = metrics.attention_metrics(s, r, masks[i])
        base = {**{c: r[c] for c in ident}, "experiment": experiment, "head_set": head_set,
                "control": "none", "intervened_pos": SINKS[0], "delta": delta}
        results.append({**base, **metrics.output_metrics(logits, r["target_value_id"], r["distractor_value_ids"]),
                        **avg, "git_commit": commit, "timestamp": stamp})
        return per_head

    batches = [list(range(i, min(i + args.batch, len(rows)))) for i in range(0, len(rows), args.batch)]
    t0 = time.time()
    for b in batches:
        logits, cap = forward(b, [], 0.0)
        for j, i in enumerate(b):
            for name in head_sets:
                per_head = record(i, logits[j], cap[j], "exp2", name, 0.0)
                if name == "retrieval":
                    sink_w[i] = np.array([h["sink_mass"] for h in per_head])
                    for (layer, head), h in zip(retrieval, per_head):
                        head_stats.append({**results[-1], "experiment": "exp1", "layer": layer, "head": head, **h})
    print(f"δ=0 done in {time.time() - t0:.0f}s", flush=True)

    for name, heads in head_sets.items():
        for delta in args.deltas:
            for b in batches:
                logits, cap = forward(b, heads, delta)
                for j, i in enumerate(b):
                    record(i, logits[j], cap[j], "exp2", name, float(delta))
            print(f"{name} δ={delta:g} done at {time.time() - t0:.0f}s", flush=True)

    # Matched sink-weight patching: give each high prompt its low partner's per-head sink weight.
    low_of = {(r["pair_id"]): i for i, r in enumerate(rows) if r["condition"] == "low"}
    high = [i for i, r in enumerate(rows) if r["condition"] == r["high_condition"]]
    eps = 1e-6
    for k in range(0, len(high), args.batch):
        b = high[k:k + args.batch]
        p0 = np.clip(np.stack([sink_w[i] for i in b]), eps, 1 - eps)
        target = np.clip(np.stack([sink_w[low_of[rows[i]["pair_id"]]] for i in b]), eps, 1 - eps)
        delta = np.log(target * (1 - p0)) - np.log(p0 * (1 - target))
        logits, cap = forward(b, retrieval, delta)
        for j, i in enumerate(b):
            record(i, logits[j], cap[j], "patch", "retrieval", np.nan)
    print(f"patching done at {time.time() - t0:.0f}s", flush=True)

    chunks = perplexity.wikitext_chunks(tok, args.ppl_chunks, args.ppl_len, args.seed)
    global ALL_POSITIONS
    ALL_POSITIONS = True
    ppl = []
    for name in ["retrieval", "random_0"]:
        for delta in [0.0] + list(args.deltas):
            def logits_fn(tokens):
                set_plan(head_sets[name] if delta != 0 else [], delta, 1)
                return model(input_ids=tokens, use_cache=False).logits
            ppl.append(perplexity.ppl_row(args.model, name, "none", float(delta), logits_fn, chunks, device))
            print(f"ppl {name} δ={delta:g}: {ppl[-1]['ppl']:.3f}", flush=True)
    ALL_POSITIONS = False

    pd.DataFrame(results).to_parquet(out / "results.parquet", index=False)
    pd.DataFrame(head_stats).to_parquet(out / "head_stats.parquet", index=False)
    pd.DataFrame(ppl).to_parquet(out / "ppl.parquet", index=False)
    print(f"wrote {len(results)} result rows to {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
