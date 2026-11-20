"""Exp 1 forward passes: unmodified model (δ = 0), attention stats for every head at the answer position.

Writes to heads/runs/<model>/ (gitignored, regenerable):
  <split>_prompts.parquet     one row per prompt: identifying columns + output metrics
  <split>_head_stats.parquet  one row per prompt x head, for ALL heads (head_set = "all")

Saving every head means the head set can be chosen or changed later without rerunning, and random
head sets come for free. Attention metrics come from analysis/metrics.py (value-token positions);
two extra columns are added here:
  sink_rel    lse(sink scores) - lse(all other scores) = logit(sink_mass). Unlike the raw pre-softmax
              sink_score, it does not move when every score at the query shifts by the same amount.
  top_region  region of the head's single strongest key (sink/target/distractors/punct/filler/other).

Usage (GPU): python heads/exp1_capture.py --model qwen2.5-1.5b --split calib eval --n-records 8
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "heads"), str(ROOT / "data"), str(ROOT / "analysis")]

from common import MODELS  # noqa: E402
import metrics  # noqa: E402

IDENT = ["model", "pair_id", "condition", "high_condition", "split", "target_slot", "N"]
REGIONS = ["sink", "target", "distractors", "punct", "filler", "other"]
CAPTURE = {}  # layer -> [batch, heads, seq] fp32 pre-softmax scores of the last query


def install_capture():
    """Wrap eager attention to record the last query's pre-softmax scores (after 1/sqrt(d))."""
    import transformers.models.llama.modeling_llama as lm
    import transformers.models.qwen2.modeling_qwen2 as qm

    for mod in (qm, lm):
        orig = mod.eager_attention_forward

        def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, _orig=orig, _mod=mod, **kw):
            k = _mod.repeat_kv(key, module.num_key_value_groups)
            CAPTURE[module.layer_idx] = torch.einsum("bhd,bhkd->bhk", query[:, :, -1].float(), k.float()) * scaling
            out, weights = _orig(module, query, key, value, attention_mask, scaling, dropout, **kw)
            CAPTURE[(module.layer_idx, "p")] = weights[:, :, -1].float()
            return out, weights

        mod.eager_attention_forward = wrapped


class CachedDecode:
    """metrics.punct_positions decodes every token; cache per id so 1000-token prompts stay cheap."""

    def __init__(self, tok):
        self.tok, self.cache = tok, {}

    def decode(self, ids):
        t = ids[0]
        if t not in self.cache:
            self.cache[t] = self.tok.decode([t])
        return self.cache[t]


def git_commit():
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip()


def run_split(model, tok, rows, n_layers, n_heads, batch, device, model_key, commit, stamp):
    plen = metrics.prefix_len(tok)
    dec = CachedDecode(tok)
    prompt_rows, head_rows = [], []
    checked = False
    for b0 in range(0, len(rows), batch):
        chunk = rows[b0:b0 + batch]
        tokens = torch.tensor([r["tokens"] for r in chunk], device=device)
        with torch.inference_mode():
            logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
        scores = torch.stack([CAPTURE[l] for l in range(n_layers)], 1)  # [b, L, H, S]
        if not checked:
            # The captured scores must reproduce the model's own attention weights at the answer position.
            p_model = torch.stack([CAPTURE[(l, "p")] for l in range(n_layers)], 1)
            err = (torch.softmax(scores, -1) - p_model).abs().max().item()
            assert err < 1e-3, f"captured scores disagree with model attention (max err {err:.2e})"
            print(f"capture check: max |softmax(scores) - attention| = {err:.1e}", flush=True)
            import faulthandler
            faulthandler.cancel_dump_traceback_later()
            checked = True
        scores = scores.cpu().numpy().reshape(len(chunk), n_layers * n_heads, -1)
        for j, r in enumerate(chunk):
            masks = metrics.region_masks(r, metrics.punct_positions(r["tokens"], dec), plen)
            s = scores[j]
            _, per_head = metrics.attention_metrics(s, r, masks)
            sink = masks["sink"]
            sink_rel = np.logaddexp.reduce(s[:, sink], -1) - np.logaddexp.reduce(s[:, ~sink], -1)
            region_of = np.empty(len(sink), dtype=object)
            for name in REGIONS:
                region_of[masks[name]] = name
            top = region_of[s.argmax(-1)]
            base = {c: r[c] for c in IDENT}
            assert base["model"] == model_key, f"prompt is for {base['model']}, not {model_key}"
            out = metrics.output_metrics(logits[j], r["target_value_id"], r["distractor_value_ids"])
            prompt_rows.append({**base, **out})
            run = {**base, "experiment": "exp1", "head_set": "all", "control": "none",
                   "intervened_pos": r["sink_positions"][0], "delta": 0.0,
                   "correct": out["correct"], "git_commit": commit, "timestamp": stamp}
            for idx, h in enumerate(per_head):
                head_rows.append({**run, "layer": idx // n_heads, "head": idx % n_heads, **h,
                                  "sink_rel": float(sink_rel[idx]), "top_region": top[idx]})
        if b0 // batch % 25 == 0:
            print(f"  {b0 + len(chunk)}/{len(rows)}", flush=True)
    return pd.DataFrame(prompt_rows), pd.DataFrame(head_rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b", choices=MODELS)
    p.add_argument("--split", nargs="+", default=["calib", "eval"])
    p.add_argument("--n-records", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", default=None, help="default heads/runs/<model>")
    args = p.parse_args()

    import faulthandler
    import json

    # If setup stalls, dump every thread's stack to the log every 2 min (cancelled after the first batch).
    faulthandler.dump_traceback_later(120, repeat=True)
    print("importing transformers", flush=True)
    from generate import load_tokenizer
    from transformers import AutoModelForCausalLM

    install_capture()
    print("loading tokenizer and model", flush=True)
    out = Path(args.out or ROOT / "heads" / "runs" / args.model)
    out.mkdir(parents=True, exist_ok=True)
    hf_name, rev = MODELS[args.model]
    tok = load_tokenizer(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # float32 like data/calibrate.py, so accuracy here matches the calibration numbers
    model = AutoModelForCausalLM.from_pretrained(hf_name, revision=rev, dtype=torch.float32,
                                                 attn_implementation="eager").to(device).eval()
    n_layers, n_heads = model.config.num_hidden_layers, model.config.num_attention_heads
    commit, stamp = git_commit(), datetime.now(timezone.utc).isoformat()

    for split in args.split:
        path = ROOT / "data" / "prompts" / args.model / f"{split}_N{args.n_records}.jsonl"
        rows = [json.loads(l) for l in open(path)]
        print(f"{split}: {len(rows)} prompts from {path} (vocab_models={rows[0].get('vocab_models')})", flush=True)
        t0 = time.time()
        prompts, heads = run_split(model, tok, rows, n_layers, n_heads, args.batch, device, args.model, commit, stamp)
        prompts.to_parquet(out / f"{split}_prompts.parquet", index=False)
        heads.to_parquet(out / f"{split}_head_stats.parquet", index=False)
        acc = prompts.groupby("condition").correct.mean().round(3).to_dict()
        print(f"{split}: done in {time.time() - t0:.0f}s; accuracy by condition {acc}", flush=True)


if __name__ == "__main__":
    main()
