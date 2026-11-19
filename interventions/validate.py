"""PLAN.md §5: validation of the δ hook on the real model (GPU). Prints PASS/FAIL per check.

  V1 δ = 0 with hooks == no hooks (bitwise)
  V2 TransformerLens logits ≈ Hugging Face logits
  V3 TL hook at δ = −2 ≈ analysis/pilot.py's HF-eager hook (an independent implementation)
  V4 δ ≠ 0 changes the answer logits (the hook edits, not just observes)
  V5 only the selected heads' answer row changes; logits at earlier positions are unchanged
  V6 achieved sink weight = closed form (add, single layer) / target (set_ratio, set_target)
  V7 with the sink's value zeroed, output scaling == δ edit
  V8 no NaNs at δ = −∞ (answer row and all-queries perplexity mode)
Also prints hook shapes and sink value norms (PLAN §3.3) for the selected heads.

Usage: python interventions/validate.py --model qwen2.5-1.5b [--top 8]
"""
import argparse
import math

import torch

import util  # noqa: F401  (sets sys.path)
from hooks import Intervention, build_plans, group_logweight, scaled_weight

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--top", type=int, default=8, help="use the top-k NIAH heads for the checks")
    p.add_argument("--n-records", type=int, default=16)
    p.add_argument("--skip-hf", action="store_true", help="skip V2/V3 (no second model copy)")
    p.add_argument("--sink-positions", type=int, nargs="+", help="if heads/results/<model>/sinks.json is missing")
    p.add_argument("--heads", nargs="+", help="layer,head pairs (if the model has no retrieval_scores.json yet)")
    args = p.parse_args()

    rows, tok = util.dev_prompts(args.model, args.n_records, pairs=2, sink_positions=args.sink_positions)
    rows = rows[:4]
    model = util.load_tl(args.model)
    device = model.cfg.device
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    heads = ([tuple(int(x) for x in h.split(",")) for h in args.heads] if args.heads
             else util.load_heads(args.model, top=args.top))
    sink = rows[0]["sink_positions"]
    tokens = torch.tensor([r["tokens"] for r in rows], device=device)
    B = len(rows)
    keys = torch.tensor([sink] * B)
    print(f"model {args.model}: {n_layers} layers × {n_heads} heads, device {device}, heads {heads}, sink {sink}")

    shapes = {}

    def shape_hook(t, hook):
        shapes[hook.name.split(".")[-1]] = tuple(t.shape)
        return t
    model.run_with_hooks(tokens[:1], fwd_hooks=[(f"blocks.0.attn.{n}", shape_hook)
                                                for n in ("hook_attn_scores", "hook_z", "hook_v", "hook_pattern")])
    print("hook shapes (layer 0):", shapes)

    with torch.inference_mode():
        base = model(tokens).float()

    def run(iv):
        with torch.inference_mode():
            out = model.run_with_hooks(tokens, fwd_hooks=iv.tl_hooks(n_layers)).float()
        return out

    # V1
    iv0 = Intervention(plans=build_plans(heads, keys, 0.0), n_heads=n_heads)
    out0 = run(iv0)
    check("V1 δ=0 hooks == no hooks", torch.equal(out0, base), f"max|diff|={(out0 - base).abs().max():.2e}")
    clean_scores = iv0.recorded

    # V4 / V5
    iv = Intervention(plans=build_plans(heads, keys, -2.0), n_heads=n_heads)
    out = run(iv)
    d_ans = (out[:, -1] - base[:, -1]).abs().max().item()
    check("V4 δ=-2 changes answer logits", d_ans > 1e-3, f"max|Δlogit|={d_ans:.3f}")
    check("V5 earlier positions unchanged", torch.equal(out[:, :-1], base[:, :-1]),
          f"max|diff|={(out[:, :-1] - base[:, :-1]).abs().max():.2e}")
    first = min(l for l, _ in heads)
    sel = {(l, h) for l, h in heads}
    untouched = [h for h in range(n_heads) if (first, h) not in sel]
    check("V5 other heads in first intervened layer unchanged",
          torch.equal(iv.recorded[first][:, untouched], clean_scores[first][:, untouched]))

    # V6 add: exact closed form in the first intervened layer (later layers see modified inputs)
    hs = [h for l, h in heads if l == first]
    a0 = group_logweight(clean_scores[first][:, hs], keys).exp()
    a1 = group_logweight(iv.recorded[first][:, hs], keys).exp()
    check("V6 add: achieved weight = a e^δ/(a e^δ + 1 - a)",
          torch.allclose(a1, scaled_weight(a0, torch.tensor(-2.0)), atol=1e-5),
          f"baseline a={a0.mean():.3f} -> {a1.mean():.3f}")
    for mode, value in [("set_ratio", 0.5), ("set_target", 0.2)]:
        ivs = Intervention(plans=build_plans(heads, keys, value, mode=mode), n_heads=n_heads)
        run(ivs)
        got = torch.stack([group_logweight(ivs.recorded[l][:, [h]], keys).exp()[:, 0] for l, h in heads], 1)
        if mode == "set_ratio":
            # target is relative to the weight the hook saw before editing, which we don't record here;
            # check it against clean weights only in the first layer, where inputs are unmodified
            want = 0.5 * torch.stack([group_logweight(clean_scores[l][:, [h]], keys).exp()[:, 0]
                                      for l, h in heads if l == first], 1)
            got = got[:, [i for i, (l, _) in enumerate(heads) if l == first]]
        else:
            want = torch.full_like(got, value)
        check(f"V6 {mode}: achieved weight = target", torch.allclose(got, want, atol=1e-5),
              f"max|err|={(got - want).abs().max():.2e}")

    # V7: zero the sink's value, then output scaling must equal the δ edit
    def zero_sink_v(v, hook):
        v = v.clone()
        pos_dim = [i for i, s in enumerate(v.shape) if s == tokens.shape[1]][0]
        idx = [slice(None)] * v.ndim
        idx[pos_dim] = sink
        v[tuple(idx)] = 0
        return v
    zv = [(f"blocks.{l}.attn.hook_v", zero_sink_v) for l in range(n_layers)]
    for delta in [-2.0, -math.inf]:
        a = Intervention(plans=build_plans(heads, keys, delta), n_heads=n_heads, record=False)
        b = Intervention(plans=build_plans(heads, keys, delta, mode="scale_output"), n_heads=n_heads, record=False)
        with torch.inference_mode():
            la = model.run_with_hooks(tokens, fwd_hooks=zv + a.tl_hooks(n_layers))[:, -1].float()
            lb = model.run_with_hooks(tokens, fwd_hooks=zv + b.tl_hooks(n_layers))[:, -1].float()
        check(f"V7 v_sink=0: output_scale == δ edit (δ={delta})", torch.allclose(la, lb, atol=1e-3, rtol=1e-4),
              f"max|diff|={(la - lb).abs().max():.2e}")

    # V8
    ivn = Intervention(plans=build_plans(heads, keys, -math.inf), n_heads=n_heads)
    outn = run(ivn)
    check("V8 δ=-inf answer row: no NaN", not torch.isnan(outn).any())
    ivp = Intervention(plans=build_plans(heads, keys[:1], -math.inf, all_queries=True), n_heads=n_heads, record=False)
    with torch.inference_mode():
        lp = model.run_with_hooks(tokens[:1], fwd_hooks=ivp.tl_hooks(n_layers)).float()
    check("V8 δ=-inf all queries: no NaN", not torch.isnan(lp).any())

    # sink value norms (diagnostic for the output-scaling control)
    vs = {}

    def grab_v(v, hook):
        vs[hook.layer()] = v.detach().float()
        return v
    with torch.inference_mode():
        model.run_with_hooks(tokens, fwd_hooks=[(f"blocks.{l}.attn.hook_v", grab_v) for l in {l for l, _ in heads}])
    print("sink value norm / mean value norm (per KV head of each selected query head):")
    for l, h in heads:
        v = vs[l]  # expect [b, pos, n_kv, d]
        if v.ndim == 4 and v.shape[1] == tokens.shape[1]:
            kv = h // (n_heads // v.shape[2])
            norms = v[:, :, kv].norm(dim=-1)  # [b, pos]
            print(f"  L{l}H{h} (kv {kv}): {(norms[:, sink[0]] / norms[:, 1:].mean(-1)).mean():.3f}")
        else:
            print(f"  L{l}H{h}: unexpected hook_v shape {tuple(v.shape)}")

    if not args.skip_hf:
        hf_checks(args, rows, tokens, base, heads, keys, out)

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    raise SystemExit(1 if n_fail else 0)


def hf_checks(args, rows, tokens, base, heads, keys, out_tl):
    """V2/V3 against Hugging Face eager attention, using analysis/pilot.py's δ hook."""
    import pilot
    from common import MODELS
    from transformers import AutoModelForCausalLM

    hf_name, rev = MODELS[args.model]
    pilot.install()
    hf = AutoModelForCausalLM.from_pretrained(hf_name, revision=rev, dtype=torch.float32,
                                              attn_implementation="eager").to(tokens.device).eval()
    pilot.SINKS[:] = rows[0]["sink_positions"]
    with torch.inference_mode():
        pilot.set_plan([], 0.0, len(rows))
        lh = hf(input_ids=tokens, use_cache=False).logits.float()
        check("V2 TL ≈ HF logits", torch.allclose(base, lh, atol=1e-3, rtol=1e-4),
              f"max|diff|={(base - lh).abs().max():.2e}")
        pilot.set_plan(heads, -2.0, len(rows))
        lh2 = hf(input_ids=tokens, use_cache=False).logits.float()
        check("V3 TL δ-hook ≈ pilot HF δ-hook (δ=-2)", torch.allclose(out_tl[:, -1], lh2[:, -1], atol=1e-3, rtol=1e-4),
              f"max|diff|={(out_tl[:, -1] - lh2[:, -1]).abs().max():.2e}")
    del hf


if __name__ == "__main__":
    main()
