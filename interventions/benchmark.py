"""Week-1 inference benchmark (PLAN.md §6, D9).

For each dtype × batch size: forward passes per hour on ~1000-token prompts, (a) plain forward,
(b) with the δ hook on the head set and answer-row recording in every layer (what the runner does).
Then precision: how much bfloat16 moves the logit margin relative to float32, at δ = 0 and δ = -2,
compared with the δ effect itself.

Usage: python interventions/benchmark.py --model qwen2.5-1.5b --batch-sizes 1 4 8 16 32
"""
import argparse
import json
import time

import torch

import util
from hooks import Intervention, build_plans


def margins(logits, rows):
    from metrics import output_metrics

    return torch.tensor([output_metrics(l, r["target_value_id"], r["distractor_value_ids"])["logit_margin"]
                         for l, r in zip(logits, rows)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    p.add_argument("--dtypes", nargs="+", default=["float32", "bfloat16"])
    p.add_argument("--top", type=int, default=16)
    p.add_argument("--n-records", type=int, default=16)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    rows, _ = util.dev_prompts(args.model, args.n_records, pairs=max(args.batch_sizes) // 6 + 2)
    heads = util.load_heads(args.model, top=args.top)
    sink = rows[0]["sink_positions"]
    report = {"model": args.model, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
              "seq_len": len(rows[0]["tokens"]), "n_heads_intervened": len(heads), "throughput": [], "precision": {}}
    answer_logits = {}

    for dtype in args.dtypes:
        model = util.load_tl(args.model, dtype=dtype)
        dev = model.cfg.device
        n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
        for bs in args.batch_sizes:
            batch = rows[:bs]
            if len(batch) < bs:
                continue
            tokens = torch.tensor([r["tokens"] for r in batch], device=dev)
            keys = torch.tensor([sink] * bs)
            for mode in ["plain", "hooked"]:
                def fwd():
                    with torch.inference_mode():
                        if mode == "plain":
                            return model(tokens)[:, -1]
                        iv = Intervention(plans=build_plans(heads, keys, -2.0), n_heads=n_heads)
                        return model.run_with_hooks(tokens, fwd_hooks=iv.tl_hooks(n_layers))[:, -1]
                try:
                    torch.cuda.reset_peak_memory_stats()
                    fwd()  # warm-up
                    torch.cuda.synchronize()
                    t0 = time.time()
                    for _ in range(args.reps):
                        fwd()
                    torch.cuda.synchronize()
                    sec = (time.time() - t0) / args.reps
                    rec = {"dtype": dtype, "batch": bs, "mode": mode, "sec_per_batch": sec,
                           "prompts_per_hour": bs * 3600 / sec,
                           "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
                except torch.cuda.OutOfMemoryError:
                    rec = {"dtype": dtype, "batch": bs, "mode": mode, "oom": True}
                    torch.cuda.empty_cache()
                report["throughput"].append(rec)
                print(rec, flush=True)

        # precision probe on all dev prompts at δ = 0 and δ = -2
        n = min(len(rows), 24)
        tokens = torch.tensor([r["tokens"] for r in rows[:n]], device=dev)
        out = {}
        for d in [0.0, -2.0]:
            chunks = []
            for i in range(0, n, 4):
                t = tokens[i:i + 4]
                iv = Intervention(plans=build_plans(heads, torch.tensor([sink] * len(t)), d), n_heads=n_heads,
                                  record=False)
                with torch.inference_mode():
                    chunks.append(model.run_with_hooks(t, fwd_hooks=iv.tl_hooks(n_layers))[:, -1].float().cpu())
            out[d] = torch.cat(chunks)
        answer_logits[dtype] = out
        del model
        torch.cuda.empty_cache()

    if {"float32", "bfloat16"} <= set(answer_logits):
        prs = rows[:min(len(rows), 24)]
        m = {dt: {d: margins(answer_logits[dt][d], prs) for d in [0.0, -2.0]} for dt in answer_logits}
        drift = (m["bfloat16"][0.0] - m["float32"][0.0]).abs()
        effect = (m["float32"][-2.0] - m["float32"][0.0]).abs()
        eff_drift = ((m["bfloat16"][-2.0] - m["bfloat16"][0.0]) - (m["float32"][-2.0] - m["float32"][0.0])).abs()
        report["precision"] = {"margin_drift_bf16_mean": drift.mean().item(), "margin_drift_bf16_max": drift.max().item(),
                               "delta_effect_fp32_mean": effect.mean().item(),
                               "delta_effect_error_bf16_mean": eff_drift.mean().item(),
                               "delta_effect_error_bf16_max": eff_drift.max().item()}
        print("precision:", report["precision"])

    path = args.out or util.ROOT / "interventions" / "results" / f"benchmark_{args.model}.json"
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
