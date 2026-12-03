"""CPU unit tests for hooks.py on synthetic tensors (no model needed).  Run: pytest -q interventions"""
import math

import pytest
import torch

from hooks import (Intervention, LayerPlan, build_plans, delta_for_target, edit_scores, group_logweight,
                   scaled_weight, scale_z)

B, H, S, D = 3, 4, 10, 5


def causal_scores(seed=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(B, H, S, S, generator=g) * 3
    s[:, :, :, 0] += 4  # make position 0 sink-like
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), 1)
    return s.masked_fill(mask, -torch.inf)


def softmax(s):
    return torch.softmax(s, -1)


def sink_keys(pos=(0,)):
    return torch.tensor([list(pos)] * B)


def test_add_matches_closed_form_and_touches_only_answer_row_of_selected_heads():
    s0 = causal_scores()
    plan = LayerPlan(heads=torch.tensor([1, 3]), keys=sink_keys(), value=torch.full((B, 2), -2.0))
    s1, _ = edit_scores(s0.clone(), plan)
    p0, p1 = softmax(s0), softmax(s1)
    a, a_new = p0[:, [1, 3], -1, 0], p1[:, [1, 3], -1, 0]
    torch.testing.assert_close(a_new, scaled_weight(a, torch.tensor(-2.0)))
    # non-sink weights in the edited rows are scaled by a common factor (1 - a')/(1 - a)
    ratio = p1[:, [1, 3], -1, 1:] / p0[:, [1, 3], -1, 1:]
    torch.testing.assert_close(ratio, ((1 - a_new) / (1 - a))[..., None].expand_as(ratio))
    # everything else unchanged, bitwise
    changed = torch.zeros_like(s0, dtype=torch.bool)
    changed[:, [1, 3], -1, 0] = True
    assert torch.equal(s1[~changed], s0[~changed])


def test_neg_inf_removes_sink_without_nans():
    s0 = causal_scores()
    plan = LayerPlan(heads=torch.tensor([0]), keys=sink_keys(), value=torch.full((B, 1), -math.inf))
    s1, _ = edit_scores(s0.clone(), plan)
    p1 = softmax(s1)
    assert not torch.isnan(p1).any()
    assert torch.all(p1[:, 0, -1, 0] == 0)


def test_multiple_sink_positions_scale_group_by_exp_delta():
    s0 = causal_scores()
    keys = sink_keys((0, 2))
    plan = LayerPlan(heads=torch.tensor([2]), keys=keys, value=torch.full((B, 1), 1.0))
    s1, _ = edit_scores(s0.clone(), plan)
    a = softmax(s0)[:, 2, -1, [0, 2]].sum(-1)
    a_new = softmax(s1)[:, 2, -1, [0, 2]].sum(-1)
    torch.testing.assert_close(a_new, scaled_weight(a, torch.tensor(1.0)))


def test_per_prompt_keys_for_nonsink_control():
    s0 = causal_scores()
    keys = torch.tensor([[3], [5], [7]])
    plan = LayerPlan(heads=torch.tensor([0]), keys=keys, value=torch.full((B, 1), -1.0))
    s1, _ = edit_scores(s0.clone(), plan)
    for b, k in enumerate([3, 5, 7]):
        assert s1[b, 0, -1, k] == s0[b, 0, -1, k] - 1
        assert torch.equal(s1[b, 0, -1, :k], s0[b, 0, -1, :k])


@pytest.mark.parametrize("ratio", [0.0, 0.25, 0.5, 2.0])
def test_set_ratio_hits_target(ratio):
    s0 = causal_scores()
    plan = LayerPlan(heads=torch.tensor([0, 1]), keys=sink_keys(), value=torch.full((B, 2), ratio), mode="set_ratio")
    s1, _ = edit_scores(s0.clone(), plan)
    a = softmax(s0)[:, [0, 1], -1, 0]
    target = torch.clamp(a * ratio, max=1 - 1e-7)
    torch.testing.assert_close(softmax(s1)[:, [0, 1], -1, 0], target, atol=1e-6, rtol=1e-5)


def test_set_target_hits_target_and_matches_precomputed_logit_formula():
    s0 = causal_scores()
    target = torch.tensor([[0.1, 0.5], [0.3, 0.9], [0.05, 0.6]])
    plan = LayerPlan(heads=torch.tensor([0, 3]), keys=sink_keys(), value=target, mode="set_target")
    s1, stash = edit_scores(s0.clone(), plan)
    torch.testing.assert_close(softmax(s1)[:, [0, 3], -1, 0], target, atol=1e-6, rtol=1e-5)
    a = softmax(s0)[:, [0, 3], -1, 0]
    logit = lambda p: torch.log(p) - torch.log1p(-p)
    torch.testing.assert_close(stash["delta"], logit(target) - logit(a), atol=1e-4, rtol=1e-4)


def test_zero_weight_group_is_left_alone():
    s0 = causal_scores()
    s0[:, 0, -1, 0] = -torch.inf
    plan = LayerPlan(heads=torch.tensor([0]), keys=sink_keys(), value=torch.full((B, 1), 0.3), mode="set_target")
    s1, _ = edit_scores(s0.clone(), plan)
    assert torch.equal(s1, s0)


def test_output_scale_equals_attention_edit_when_sink_value_is_zero():
    """PLAN V7: with v_sink = 0, rescaling the head output reproduces the δ edit exactly."""
    s0 = causal_scores()
    v = torch.randn(B, H, S, D)
    v[:, :, 0] = 0
    heads = torch.tensor([1, 2])
    for delta in [-2.0, -math.inf, 1.0]:
        val = torch.full((B, 2), delta)
        s_add, _ = edit_scores(s0.clone(), LayerPlan(heads, sink_keys(), val))
        z_add = softmax(s_add) @ v  # [B, H, S, D]
        _, stash = edit_scores(s0.clone(), LayerPlan(heads, sink_keys(), val, mode="scale_output"))
        z = (softmax(s0) @ v).transpose(1, 2).contiguous()  # [B, S, H, D] like hook_z
        z = scale_z(z, heads, stash["factor"], H)
        torch.testing.assert_close(z.transpose(1, 2), z_add, atol=1e-5, rtol=1e-5)
        # flattened [B, S, H*D] layout gives the same
        zf = (softmax(s0) @ v).transpose(1, 2).reshape(B, S, H * D)
        zf = scale_z(zf, heads, stash["factor"], H)
        torch.testing.assert_close(zf.view(B, S, H, D).transpose(1, 2), z_add, atol=1e-5, rtol=1e-5)


def test_output_scale_gap_matches_sink_value_formula():
    """With v_sink != 0 the gap is v_sink (a' - a)/(1 - a)  (PLAN §3.3)."""
    s0 = causal_scores()
    v = torch.randn(B, H, S, D)
    heads = torch.tensor([0])
    val = torch.full((B, 1), -2.0)
    s_add, _ = edit_scores(s0.clone(), LayerPlan(heads, sink_keys(), val))
    z_add = (softmax(s_add) @ v)[:, 0, -1]
    _, stash = edit_scores(s0.clone(), LayerPlan(heads, sink_keys(), val, mode="scale_output"))
    z_scaled = (softmax(s0) @ v)[:, 0, -1] * stash["factor"][:, :1]
    a = softmax(s0)[:, 0, -1, 0]
    a_new = scaled_weight(a, torch.tensor(-2.0))
    torch.testing.assert_close(z_add - z_scaled, v[:, 0, 0] * ((a_new - a) / (1 - a))[:, None], atol=1e-5, rtol=1e-4)


def test_all_queries_mode_skips_queries_at_or_before_sink():
    s0 = causal_scores()
    plan = LayerPlan(heads=torch.tensor([0]), keys=sink_keys(), value=torch.full((B, 1), -math.inf), all_queries=True)
    s1, _ = edit_scores(s0.clone(), plan)
    assert torch.equal(s1[:, 0, 0], s0[:, 0, 0])
    assert torch.all(torch.isneginf(s1[:, 0, 1:, 0]))
    assert not torch.isnan(softmax(s1)).any()


def test_build_plans_groups_by_layer_and_keeps_value_columns():
    heads = [(14, 3), (19, 5), (14, 0)]
    value = torch.tensor([[1.0, 2.0, 3.0]] * B)
    plans = build_plans(heads, sink_keys(), value)
    assert plans[14].heads.tolist() == [3, 0] and plans[14].value[0].tolist() == [1.0, 3.0]
    assert plans[19].heads.tolist() == [5] and plans[19].value[0].tolist() == [2.0]


def test_intervention_records_post_edit_scores():
    s0 = causal_scores()
    iv = Intervention(plans=build_plans([(0, 2)], sink_keys(), -1.0), n_heads=H)
    out = iv.scores_hook(0)(s0.clone())
    assert torch.equal(iv.recorded[0], out[:, :, -1, :])
    assert iv.recorded[0][0, 2, 0] == s0[0, 2, -1, 0] - 1
    assert group_logweight(iv.recorded[0][:, [2]], sink_keys()).shape == (B, 1)


def test_zero_output_zeroes_only_selected_heads_at_answer_position():
    s0 = causal_scores()
    heads = torch.tensor([1, 3])
    plan = LayerPlan(heads, sink_keys(), torch.zeros(B, 2), mode="zero_output")
    s1, stash = edit_scores(s0.clone(), plan)
    assert torch.equal(s1, s0)  # attention untouched
    z = torch.randn(B, S, H, D)
    z1 = scale_z(z.clone(), heads, stash["factor"], H)
    assert torch.all(z1[:, -1, [1, 3]] == 0)
    assert torch.equal(z1[:, -1, [0, 2]], z[:, -1, [0, 2]])
    assert torch.equal(z1[:, :-1], z[:, :-1])
