"""Attention-sink interventions as hook functions (see PLAN.md §1, §3, §4).

The edits are written against plain tensors so they can be unit-tested without a model:

- scores: pre-softmax attention scores [batch, heads, q_pos, k_pos], after 1/sqrt(d) scaling and the
  causal mask (TransformerLens `blocks.{L}.attn.hook_attn_scores`).
- z: per-head attention output before W_O (TransformerLens `blocks.{L}.attn.hook_z`), either
  [batch, pos, heads, d_head] or [batch, pos, heads * d_head].

A `Plan` says, per layer, which query heads to touch, which key positions form the intervened group
(the sink, or a non-sink control token, possibly different per prompt), and what to do:

  add          scores[b, h, -1, keys] += value[b, h]                  (δ; -inf allowed)
  set_ratio    set the group's weight at the answer row to value[b, h] × its current weight
  set_target   set the group's weight at the answer row to value[b, h] (matched patching, online)
  zero_output  ablation: leave attention alone and set z[b, -1, h] to 0 (value is ignored)
  scale_output leave attention alone; multiply z[b, -1, h] by (1 - a')/(1 - a), where a is the
               group's current weight and a' = a e^δ / (a e^δ + 1 - a) with δ = value[b, h]

The set_* modes compute δ from the scores the hook actually sees, so a target is hit exactly even
when earlier layers were also modified (PLAN.md D8). Adding the same δ to every key of the group
multiplies the group's total weight by e^δ, which is what makes these closed forms exact.

`all_queries=True` (add only, perplexity check) applies δ to every query after the last key of the
group instead of only the answer row; queries at or before it are skipped since they may have
nothing else to attend to.
"""
from dataclasses import dataclass, field

import torch

MODES = ("add", "set_ratio", "set_target", "scale_output", "zero_output")


@dataclass
class LayerPlan:
    heads: torch.Tensor          # [nh] long, query-head indices in this layer
    keys: torch.Tensor           # [batch, nk] long, key positions of the intervened group
    value: torch.Tensor          # [batch, nh] float: δ, ratio, target weight, or δ (scale_output)
    mode: str = "add"
    all_queries: bool = False

    def __post_init__(self):
        assert self.mode in MODES, self.mode
        assert not (self.all_queries and self.mode != "add"), "all_queries only for mode=add"
        assert self.keys.ndim == 2 and self.value.ndim == 2


def group_logweight(row, keys):
    """log of the attention weight the key group gets: row [b, nh, S], keys [b, nk] -> [b, nh]."""
    idx = keys[:, None, :].expand(-1, row.shape[1], -1)
    return torch.logsumexp(row.gather(-1, idx), -1) - torch.logsumexp(row, -1)


def _logit_from_log(logp):
    """logit(p) = log p - log(1 - p) from log p, stable near 0 and 1."""
    return logp - torch.log1p(-torch.exp(logp).clamp(max=1 - 1e-12))


def delta_for_target(row, keys, target):
    """δ that makes the group's weight equal `target` ([b, nh], in [0, 1)). target 0 -> -inf."""
    logp = group_logweight(row, keys)
    t = target.to(row.dtype).clamp(max=1 - 1e-7)
    logit_t = torch.where(t > 0, torch.log(t.clamp(min=1e-38)) - torch.log1p(-t), torch.full_like(t, -torch.inf))
    delta = logit_t - _logit_from_log(logp)
    # a group with zero weight (already removed) cannot be rescaled: leave it alone
    return torch.where(torch.isneginf(logp), torch.zeros_like(delta), delta)


def scaled_weight(a, delta):
    """a' after adding δ to the group's scores, given its current weight a."""
    e = torch.exp(delta)
    return a * e / (a * e + 1 - a)


def _add_to_rows(scores, heads, keys, delta, q):
    """scores[b, heads[j], q, keys[b, k]] += delta[b, j] for all b, j, k (in place)."""
    b_idx = torch.arange(scores.shape[0], device=scores.device)[:, None, None]
    h_idx = heads.to(scores.device)[None, :, None]
    k_idx = keys.to(scores.device)[:, None, :]
    d = delta.to(device=scores.device, dtype=scores.dtype)[:, :, None].expand(-1, -1, keys.shape[1])
    scores[b_idx, h_idx, q, k_idx] = scores[b_idx, h_idx, q, k_idx] + d


def edit_scores(scores, plan: LayerPlan):
    """Apply the plan's score edit in place and return (scores, stash).

    stash holds what the z hook needs for scale_output: the per-head output factor [b, nh].
    """
    heads = plan.heads.to(scores.device)
    keys = plan.keys.to(scores.device)
    value = plan.value.to(device=scores.device, dtype=torch.float32)
    stash = {}
    if plan.mode == "add" and plan.all_queries:
        # same key group for the whole batch is assumed (true for sink positions)
        first_q = int(keys.max()) + 1
        for k in keys[0].tolist():
            scores[:, heads, first_q:, k] += value.to(scores.dtype)[:, :, None]
        return scores, stash

    if plan.mode == "zero_output":  # attention untouched; the z hook zeroes the output
        stash["factor"] = torch.zeros(scores.shape[0], len(heads))
        return scores, stash
    row = scores[:, heads, -1, :].float()  # [b, nh, S]
    if plan.mode == "add":
        delta = value
    elif plan.mode == "set_ratio":
        delta = delta_for_target(row, keys, value * group_logweight(row, keys).exp())
    elif plan.mode == "set_target":
        delta = delta_for_target(row, keys, value)
    else:  # scale_output: attention untouched
        a = group_logweight(row, keys).exp()
        a_new = scaled_weight(a, value)
        stash["factor"] = (1 - a_new) / (1 - a)
        return scores, stash
    _add_to_rows(scores, heads, keys, delta, -1)
    stash["delta"] = delta
    return scores, stash


def scale_z(z, heads, factor, n_heads):
    """Multiply the answer-position output of `heads` by factor [b, nh] (in place)."""
    f = factor.to(device=z.device, dtype=z.dtype)
    h = heads.to(z.device)
    if z.ndim == 4:  # [b, pos, H, d]
        z[:, -1, h, :] *= f[:, :, None]
    else:  # [b, pos, H*d]
        d = z.shape[-1] // n_heads
        zz = z[:, -1].view(z.shape[0], n_heads, d)
        zz[:, h, :] *= f[:, :, None]
    return z


@dataclass
class Intervention:
    """Per-layer plans plus recording of the answer-row scores the softmax actually sees."""
    plans: dict = field(default_factory=dict)   # layer -> LayerPlan
    n_heads: int = 0
    record: bool = True
    record_layers: object = None                   # None = all layers
    recorded: dict = field(default_factory=dict)  # layer -> [b, H, S] float32 cpu (after edits)
    stashes: dict = field(default_factory=dict)   # layer -> stash from edit_scores

    def scores_hook(self, layer):
        def hook(scores, hook=None):
            plan = self.plans.get(layer)
            if plan is not None:
                scores, self.stashes[layer] = edit_scores(scores, plan)
            if self.record and (self.record_layers is None or layer in self.record_layers):
                self.recorded[layer] = scores[:, :, -1, :].detach().float().cpu()
            return scores
        return hook

    def z_hook(self, layer):
        def hook(z, hook=None):
            stash = self.stashes.get(layer, {})
            if "factor" in stash:
                z = scale_z(z, self.plans[layer].heads, stash["factor"], self.n_heads)
            return z
        return hook

    def tl_hooks(self, n_layers):
        """fwd_hooks for TransformerLens run_with_hooks."""
        hooks = []
        rec = set(range(n_layers) if self.record_layers is None else self.record_layers) if self.record else set()
        layers = sorted(rec | set(self.plans))
        hooks += [(f"blocks.{l}.attn.hook_attn_scores", self.scores_hook(l)) for l in layers]
        hooks += [(f"blocks.{l}.attn.hook_z", self.z_hook(l))
                  for l, p in self.plans.items() if p.mode in ("scale_output", "zero_output")]
        return hooks

    def answer_scores(self, layers_heads):
        """[b, len(layers_heads), S] recorded answer-row scores for a list of (layer, head)."""
        return torch.stack([self.recorded[l][:, h] for l, h in layers_heads], 1)


def build_plans(head_list, keys, value, mode="add", all_queries=False):
    """head_list: [(layer, head)]; keys: [b, nk] long; value: scalar, [b] or [b, len(head_list)].

    Returns {layer: LayerPlan}. Columns of `value` follow head_list order.
    """
    keys = torch.as_tensor(keys, dtype=torch.long)
    if keys.ndim == 1:
        keys = keys[None]
    b = keys.shape[0]
    v = torch.as_tensor(value, dtype=torch.float32)
    if v.ndim == 0:
        v = v.expand(b, len(head_list))
    elif v.ndim == 1:
        v = v[:, None].expand(b, len(head_list))
    by_layer = {}
    for j, (layer, head) in enumerate(head_list):
        by_layer.setdefault(layer, []).append((head, j))
    return {layer: LayerPlan(heads=torch.tensor([h for h, _ in items]), keys=keys,
                             value=v[:, [j for _, j in items]].clone(), mode=mode, all_queries=all_queries)
            for layer, items in by_layer.items()}
