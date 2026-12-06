"""Experiment runner for research question 2 (PLAN.md §1, §3, §4, §7).

One clean pass (δ = 0) per prompt supplies: the δ = 0 baseline rows of every configuration, the
Exp 1 per-head table, the non-sink token choice, the patching targets and the sink value norms.
Then each configuration is run at every non-zero setting.

Configurations (rows of `results`, keyed by experiment / head_set / control as analysis/stats.py
expects; every configuration gets its own δ = 0 rows):

  main            exp2        retrieval  none           δ grid
  random          exp2        random_k   none           --random-deltas
  nonsink         exp2        retrieval  nonsink        δ grid on the top filler token (per prompt)
  nonsink_punct   exp2        retrieval  nonsink_punct  δ grid on the top punctuation token
  output_scale    exp2        retrieval  output_scale   δ grid, attention untouched (D2, §3.3)
  ratio           exp2_ratio  retrieval  none           sink weight × c; `delta` = log c, `ratio` = c (D4)
  patch           patch / patch_precomputed             high prompts get low partner's sink weights (§4)

exp2_ratio and patch_precomputed rows go to results_extra.parquet (same columns; to analyse them with
analysis/stats.py, pass that table on its own or concatenated with the δ = 0 rows it already has).
  ppl             separate table                        δ at all queries (§3.5)

Usage:
  python interventions/run.py --model qwen2.5-1.5b --prompts data/prompts/qwen2.5-1.5b/eval_N32.jsonl \
      --heads heads/results/qwen2.5-1.5b/retrieval_scores.json --top 16 --out interventions/results/qwen_eval
  python interventions/run.py --dev 4 ...        # small generated prompt set for testing
"""
import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import util
from heads import layer_matched_random_sets
from hooks import Intervention, build_plans, group_logweight

IDENT = ["model", "pair_id", "condition", "high_condition", "split", "target_slot", "N"]
ALL_PARTS = ["main", "random", "nonsink", "nonsink_punct", "output_scale", "ratio", "patch", "ppl", "distractor"]
DEFAULT_PARTS = [x for x in ALL_PARTS if x != "distractor"]  # positive control is opt-in
EXTRA_EXPERIMENTS = ["exp2_ratio", "patch_precomputed"]  # written to results_extra.parquet


def parse_delta(x):
    return -math.inf if x in ("neginf", "-inf") else float(x)


class Runner:
    def __init__(self, args):
        self.args = args
        self.model = util.load_tl(args.model)
        self.dev = self.model.cfg.device
        self.n_layers, self.n_heads = self.model.cfg.n_layers, self.model.cfg.n_heads
        if args.dev:
            self.rows, self.tok = util.dev_prompts(args.model, args.dev_n_records, pairs=args.dev)
        else:
            from generate import load_tokenizer
            self.rows, self.tok = util.load_prompts(args.prompts), load_tokenizer(args.model)
        if args.n_shards > 1:
            self.rows = [r for r in self.rows if r["pair_id"] % args.n_shards == args.shard]
        lens = {len(r["tokens"]) for r in self.rows}
        assert len(lens) == 1, f"prompts must share one length for unpadded batching (D10), got {lens}"
        self.sink = self.rows[0]["sink_positions"]
        assert all(r["sink_positions"] == self.sink for r in self.rows)

        import metrics
        self.metrics = metrics
        plen = metrics.prefix_len(self.tok)
        self.masks = []
        for r in self.rows:
            m = metrics.region_masks(r, metrics.punct_positions(r["tokens"], self.tok), plen)
            # punctuation inside the filler region only (not prefix, records or question): PLAN §3.2
            region = np.zeros(len(r["tokens"]), bool)
            region[plen:r["question_start"]] = True
            for s, e in r["record_spans"]:
                region[s:e] = False
            m["punct_filler"] = m["punct"] & region
            self.masks.append(m)

        self.heads = util.load_heads(args.heads or args.model, top=args.top)
        if args.random_sets:
            rs = json.loads(Path(args.random_sets).read_text())["random"]
            self.random_sets = {k: [tuple(h) for h in v] for k, v in rs.items()}
        else:
            sets = layer_matched_random_sets(self.heads, self.n_layers, self.n_heads, args.n_random,
                                             util.load_heads(args.exclude_heads or args.model), args.seed)
            self.random_sets = {f"random_{k}": s for k, s in enumerate(sets)}
        self.head_sets = {"retrieval": self.heads, **self.random_sets}
        self.layers_needed = sorted({l for hs in self.head_sets.values() for l, _ in hs})

        self.stamp = datetime.now(timezone.utc).isoformat()
        self.commit = util.git_commit()
        self.results, self.head_stats = [], []
        self.batches = [list(range(i, min(i + args.batch, len(self.rows)))) for i in range(0, len(self.rows), args.batch)]

    # ---- forward passes -------------------------------------------------------------------
    def forward(self, idx, plans=None, extra_hooks=(), record_all=False):
        iv = Intervention(plans=plans or {}, n_heads=self.n_heads,
                          record_layers=None if record_all else self.layers_needed)
        tokens = torch.tensor([self.rows[i]["tokens"] for i in idx], device=self.dev)
        with torch.inference_mode():
            logits = self.model.run_with_hooks(tokens, fwd_hooks=iv.tl_hooks(self.n_layers) + list(extra_hooks))
        return logits[:, -1].float().cpu(), iv

    def keys_for(self, idx, positions=None):
        if positions is None:
            return torch.tensor([self.sink] * len(idx))
        return torch.tensor([[positions[i]] for i in idx])

    # ---- rows -------------------------------------------------------------------------------
    def add_rows(self, idx, logits, iv, head_set, experiment, control, delta, intervened, ratio=np.nan):
        hl = self.head_sets[head_set]
        scores = iv.answer_scores(hl)  # [b, nh, S]
        for j, i in enumerate(idx):
            r = self.rows[i]
            avg, heads = self.metrics.attention_metrics(scores[j], r, self.masks[i])
            row = {**{c: r[c] for c in IDENT}, "experiment": experiment, "head_set": head_set, "control": control,
                   "intervened_pos": intervened[i] if isinstance(intervened, dict) else intervened,
                   "delta": delta, "ratio": ratio,
                   **self.metrics.output_metrics(logits[j], r["target_value_id"], r["distractor_value_ids"]),
                   **avg, "git_commit": self.commit, "timestamp": self.stamp}
            self.results.append(row)

    def add_head_stats(self, idx, iv):
        """Exp 1 per-head table at δ = 0 for ALL heads (from the clean pass, no extra forwards), so Exp 1
        can be analysed for any head set later. `in_<set>` columns mark membership of the run's head sets."""
        all_heads = [(l, h) for l in range(self.n_layers) for h in range(self.n_heads)]
        scores = iv.answer_scores(all_heads)  # [b, L*H, S]
        member = {"in_retrieval": set(self.heads)}
        for j, i in enumerate(idx):
            r = self.rows[i]
            _, heads = self.metrics.attention_metrics(scores[j], r, self.masks[i])
            for (layer, head), h in zip(all_heads, heads):
                self.head_stats.append({**{c: r[c] for c in IDENT}, "experiment": "exp1", "head_set": "all",
                                        "control": "none", "intervened_pos": self.sink[0], "delta": 0.0,
                                        "layer": layer, "head": head,
                                        **{k: (layer, head) in v for k, v in member.items()}, **h,
                                        "git_commit": self.commit, "timestamp": self.stamp})

    # ---- clean pass -------------------------------------------------------------------------
    def clean_pass(self):
        """δ = 0 for every prompt; stores per-prompt sink weights, top non-sink tokens, value norms."""
        a = self.args
        self.clean_sink_w = {}                      # row index -> [n retrieval heads] sink weight
        self.top_tok = {"nonsink": {}, "nonsink_punct": {}}
        vnorm = {}
        heads_by_layer = {}
        for l, h in self.heads:
            heads_by_layer.setdefault(l, []).append(h)

        def grab_v(v, hook):
            l = hook.layer()
            n = v.float().norm(dim=-1)  # [b, pos, n_kv]
            ratio = n[:, self.sink[0]] / n[:, 1:].mean(1)  # [b, n_kv]
            group = self.n_heads // v.shape[2]
            for h in heads_by_layer[l]:
                vnorm.setdefault((l, h), []).extend(ratio[:, h // group].tolist())
            return v
        v_hooks = [(f"blocks.{l}.attn.hook_v", grab_v) for l in heads_by_layer]

        for idx in self.batches:
            logits, iv = self.forward(idx, extra_hooks=v_hooks, record_all=True)
            self.add_head_stats(idx, iv)
            scores = iv.answer_scores(self.heads)  # [b, nh, S]
            w = torch.softmax(scores, -1)
            sink_w = group_logweight(scores, self.keys_for(idx)).exp()
            mean_w = w.mean(1)  # [b, S] head-averaged weights
            for j, i in enumerate(idx):
                self.clean_sink_w[i] = sink_w[j].numpy()
                for name, mask in [("nonsink", "filler"), ("nonsink_punct", "punct_filler")]:
                    m = torch.from_numpy(self.masks[i][mask])
                    assert m.any(), f"prompt {i} has no {mask} token for the {name} control"
                    self.top_tok[name][i] = int(torch.where(m, mean_w[j], torch.tensor(-1.0)).argmax())
            for hs in self.head_sets:
                if hs.startswith("random") and "random" not in a.parts:
                    continue
                self.add_rows(idx, logits, iv, hs, "exp2", "none", 0.0, self.sink[0])
            for control in ["nonsink", "nonsink_punct", "output_scale", "distractor"]:
                if control in a.parts:
                    pos = self.top_tok[control] if control.startswith("nonsink") else self.sink[0]
                    self.add_rows(idx, logits, iv, "retrieval", "exp2", control, 0.0, pos)
            if "ratio" in a.parts:
                self.add_rows(idx, logits, iv, "retrieval", "exp2_ratio", "none", 0.0, self.sink[0], ratio=1.0)
        self.value_norms = pd.DataFrame([{"model": a.model, "layer": l, "head": h, "sink_v_over_mean_v": float(np.mean(v))}
                                         for (l, h), v in sorted(vnorm.items())])

    # ---- sweeps -----------------------------------------------------------------------------
    def sweep(self, head_set, deltas, control="none", experiment="exp2", mode="add"):
        hl = self.head_sets[head_set]
        for d in deltas:
            if d == (1 if mode == "set_ratio" else 0):  # that is the clean pass
                continue
            for idx in self.batches:
                value = d
                if control == "distractor":  # positive control: δ on the distractor value tokens
                    keys, value, intervened = self.distractor_keys(idx, d)
                elif control.startswith("nonsink"):
                    pos = self.top_tok[control]
                    keys, intervened = self.keys_for(idx, pos), pos
                else:
                    keys, intervened = self.keys_for(idx), self.sink[0]
                plan_mode = "scale_output" if control == "output_scale" else mode
                logits, iv = self.forward(idx, build_plans(hl, keys, value, mode=plan_mode))
                if mode == "set_ratio":
                    self.add_rows(idx, logits, iv, head_set, experiment, control, math.log(d) if d > 0 else -math.inf,
                                  intervened, ratio=d)
                else:
                    self.add_rows(idx, logits, iv, head_set, experiment, control, d, intervened)
            self.log(f"{experiment} {head_set} {control} {mode} {d:g}")

    def distractor_keys(self, idx, d):
        """Keys = each prompt's distractor value positions (padded by repetition; duplicates are harmless
        since the edit writes the same value). Prompts without distractors (nodist) get the sink with δ = 0,
        i.e. no change. Returns keys [b, nk], value [b], intervened {row: first distractor position or -1}."""
        pos = {i: [int(v) for v in np.flatnonzero(self.masks[i]["distractors"])] for i in idx}
        nk = max(1, max(len(v) for v in pos.values()))
        keys, value, intervened = [], [], {}
        for i in idx:
            p = pos[i]
            if p:
                keys.append((p * nk)[:nk]); value.append(d); intervened[i] = p[0]
            else:
                keys.append([self.sink[0]] * nk); value.append(0.0); intervened[i] = -1
        return torch.tensor(keys), torch.tensor(value), intervened

    def patch(self):
        """Give each high prompt its low partner's per-head sink weight (online and precomputed)."""
        low = {self.rows[i]["pair_id"]: i for i in range(len(self.rows)) if self.rows[i]["condition"] == "low"}
        high = [i for i, r in enumerate(self.rows) if r["condition"] == r["high_condition"] and r["pair_id"] in low]
        eps = 1e-6
        for k in range(0, len(high), self.args.batch):
            idx = high[k:k + self.args.batch]
            target = np.clip(np.stack([self.clean_sink_w[low[self.rows[i]["pair_id"]]] for i in idx]), eps, 1 - eps)
            a_high = np.clip(np.stack([self.clean_sink_w[i] for i in idx]), eps, 1 - eps)
            logit = lambda p: np.log(p) - np.log1p(-p)
            for experiment, mode, value in [("patch", "set_target", target),
                                            ("patch_precomputed", "add", logit(target) - logit(a_high))]:
                logits, iv = self.forward(idx, build_plans(self.heads, self.keys_for(idx), torch.tensor(value), mode=mode))
                self.add_rows(idx, logits, iv, "retrieval", experiment, "none", np.nan, self.sink[0])
        self.log("patch")

    def perplexity(self):
        import perplexity

        a = self.args
        chunks = perplexity.wikitext_chunks(self.tok, a.ppl_chunks, a.ppl_len, a.seed)
        rows = []
        for hs in ["retrieval", "random_0"]:
            for d in [0.0] + [x for x in a.deltas if x != 0]:
                def logits_fn(tokens, hs=hs, d=d):
                    plans = {} if d == 0 else build_plans(self.head_sets[hs], torch.tensor([self.sink]), d,
                                                          all_queries=True)
                    iv = Intervention(plans=plans, n_heads=self.n_heads, record=False)
                    return self.model.run_with_hooks(tokens, fwd_hooks=iv.tl_hooks(self.n_layers))
                rows.append(perplexity.ppl_row(a.model, hs, "none", d, logits_fn, chunks, self.dev))
                self.log(f"ppl {hs} δ={d:g}: {rows[-1]['ppl']:.3f}")
        return pd.DataFrame(rows)

    def log(self, msg):
        print(f"[{time.time() - self.t0:7.0f}s] {msg}", flush=True)

    def run(self):
        a = self.args
        self.t0 = time.time()
        print(f"{len(self.rows)} prompts, {len(self.heads)} retrieval heads, {len(self.random_sets)} random sets, "
              f"sink {self.sink}, parts {a.parts}", flush=True)
        self.clean_pass()
        self.log("clean pass")
        if "main" in a.parts:
            self.sweep("retrieval", a.deltas)
        for control in ["nonsink", "nonsink_punct", "output_scale"]:
            if control in a.parts:
                self.sweep("retrieval", a.deltas, control=control)
        if "distractor" in a.parts:
            self.sweep("retrieval", a.deltas, control="distractor")
        if "ratio" in a.parts:
            self.sweep("retrieval", a.ratios, experiment="exp2_ratio", mode="set_ratio")
        if "random" in a.parts:
            for hs in self.random_sets:
                self.sweep(hs, a.random_deltas)
        if "patch" in a.parts:
            self.patch()
        ppl = self.perplexity() if "ppl" in a.parts else None

        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        sfx = f"_shard{a.shard}" if a.n_shards > 1 else ""
        # analysis/plots.py filters by head_set/control but not experiment, so the extra variants
        # (fixed-fraction, precomputed patching) go in their own file to keep results.parquet in
        # exactly the agreed schema.
        res = pd.DataFrame(self.results)
        extra = res.experiment.isin(EXTRA_EXPERIMENTS)
        res[~extra].to_parquet(out / f"results{sfx}.parquet", index=False)
        if extra.any():
            res[extra].to_parquet(out / f"results_extra{sfx}.parquet", index=False)
        pd.DataFrame(self.head_stats).to_parquet(out / f"head_stats{sfx}.parquet", index=False)
        self.value_norms.to_parquet(out / f"sink_value_norms{sfx}.parquet", index=False)
        if ppl is not None:
            ppl.to_parquet(out / "ppl.parquet", index=False)
        (out / f"config{sfx}.json").write_text(json.dumps(
            {**{k: (v if not isinstance(v, float) or math.isfinite(v) else str(v)) for k, v in vars(a).items()},
             "deltas": [str(d) for d in a.deltas], "random_deltas": [str(d) for d in a.random_deltas],
             "retrieval_heads": self.heads, "random_sets": self.random_sets, "n_prompts": len(self.rows),
             "git_commit": self.commit}, indent=1, default=str))
        self.log(f"wrote {len(self.results)} result rows, {len(self.head_stats)} head rows to {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--prompts", help="JSONL from data/generate.py")
    p.add_argument("--dev", type=int, default=0, help="instead of --prompts: generate this many pairs per family")
    p.add_argument("--dev-n-records", type=int, default=16)
    p.add_argument("--heads", default=None, help="head file (default: the model's NIAH list)")
    p.add_argument("--top", type=int, default=None, help="use the top-k heads by NIAH score")
    p.add_argument("--random-sets", default=None, help="JSON from heads.py (default: generate with --seed)")
    p.add_argument("--exclude-heads", default=None,
                   help="heads random sets must avoid (default: the model's NIAH list; all its retrieval_heads are used)")
    p.add_argument("--n-random", type=int, default=20)
    p.add_argument("--parts", nargs="+", default=DEFAULT_PARTS, choices=ALL_PARTS)
    p.add_argument("--deltas", type=parse_delta, nargs="+", default=[-math.inf, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 6])
    p.add_argument("--random-deltas", type=parse_delta, nargs="+", default=[-math.inf, -2, 2])
    p.add_argument("--ratios", type=float, nargs="+", default=[0.0, 0.25, 0.5, 2.0])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--ppl-chunks", type=int, default=64)
    p.add_argument("--ppl-len", type=int, default=1024)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    assert args.dev or args.prompts, "give --prompts or --dev"
    Runner(args).run()


if __name__ == "__main__":
    main()
