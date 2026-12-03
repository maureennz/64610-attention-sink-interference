import math

import numpy as np
import pandas as pd
import pytest
import torch

import fake_data
import metrics
import perplexity
import pilot
import stats

pilot._load_prompt_code()  # puts data/ and heads/ on the path (stubs transformer_lens if missing)


# --- metrics ---------------------------------------------------------------------------------

def test_output_metrics():
    logits = np.zeros(10)
    logits[[3, 5, 7]] = [4.0, 2.0, 1.0]
    m = metrics.output_metrics(logits, 3, [5, 7])
    assert m["logit_margin"] == 2.0
    assert m["logodds_target"] == pytest.approx(4 - np.logaddexp(2, 1))
    assert m["correct"] and not m["intrusion"]
    m = metrics.output_metrics(logits, 5, [3, 7])
    assert m["logit_margin"] == -2.0 and not m["correct"] and m["intrusion"]


def test_output_metrics_match_calibrate():
    """Two independent implementations (ours and data/calibrate.py) must agree."""
    from calibrate import Calibrator

    rng = np.random.default_rng(0)
    rows = [{"model": "m", "pair_id": i, "condition": "low", "high_condition": "lex", "split": "calib",
             "target_slot": 0, "N": 4, "reference_N": 4, "target_value_id": int(t),
             "distractor_value_ids": [int(x) for x in d]}
            for i, (t, *d) in enumerate(rng.choice(50, size=(20, 4), replace=True))]
    logits = rng.normal(size=(20, 50)).astype(np.float32)
    logits[np.arange(5), [r["target_value_id"] for r in rows[:5]]] += 5  # some correct
    for row, l, theirs in zip(rows, logits, Calibrator.predictions(rows, logits)):
        ours = metrics.output_metrics(torch.from_numpy(l), row["target_value_id"], row["distractor_value_ids"])
        for k, v in ours.items():
            assert theirs[k] == pytest.approx(v, abs=1e-5), k


def toy_prompt():
    # 0 sink | 1-2 prefix | 3-4 filler | 5-7 record0 (value 7) | 8 filler '.' | 9-11 record1 (value 11) | 12-13 question
    return {"tokens": list(range(14)), "target_slot": 1, "sink_positions": [0], "value_positions": [7, 11],
            "record_spans": [[5, 8], [9, 12]], "question_start": 12}


def test_region_masks_partition():
    masks = metrics.region_masks(toy_prompt(), punct=[8, 12], prefix_len=3)
    total = sum(m.astype(int) for m in masks.values())
    assert (total == 1).all()
    assert masks["filler"].nonzero()[0].tolist() == [3, 4]
    assert masks["punct"].nonzero()[0].tolist() == [8, 12]
    assert masks["target"].nonzero()[0].tolist() == [11]


def test_attention_metrics():
    prompt = toy_prompt()
    masks = metrics.region_masks(prompt, punct=[8], prefix_len=3)
    scores = np.zeros((2, 14))
    scores[:, 11] = [3.0, 1.0]
    scores[:, 7] = [1.0, 2.0]
    avg, per_head = metrics.attention_metrics(torch.tensor(scores), prompt, masks)
    assert [h["qk_margin"] for h in per_head] == [2.0, -1.0]
    parts = ["sink_mass", "attn_target", "attn_distractors", "attn_punct", "attn_filler", "attn_other"]
    assert sum(avg[k] for k in parts) == pytest.approx(1.0)
    nodist = {**prompt, "target_slot": 0, "value_positions": [11]}
    avg, _ = metrics.attention_metrics(scores, nodist, metrics.region_masks(nodist, [8], 3))
    assert np.isnan(avg["qk_margin"])


def test_two_sink_positions_act_as_one():
    prompt = {**toy_prompt(), "sink_positions": [0, 1]}
    scores = np.zeros((1, 14))
    scores[0, :2] = [2.0, 1.0]
    avg, _ = metrics.attention_metrics(scores, prompt, metrics.region_masks(prompt, [], 3))
    assert avg["sink_score"] == pytest.approx(np.logaddexp(2, 1))
    p = np.exp(scores[0]) / np.exp(scores[0]).sum()
    assert avg["sink_mass"] == pytest.approx(p[:2].sum())


def test_sink_rel_is_logit_of_mass_and_shift_invariant():
    prompt = toy_prompt()
    masks = metrics.region_masks(prompt, [8], 3)
    scores = np.random.default_rng(0).normal(size=(3, 14))
    avg, heads = metrics.attention_metrics(scores, prompt, masks)
    for h in heads:
        assert h["sink_rel"] == pytest.approx(np.log(h["sink_mass"] / (1 - h["sink_mass"])))
    shifted, _ = metrics.attention_metrics(scores + 5.0, prompt, masks)
    assert shifted["sink_rel"] == pytest.approx(avg["sink_rel"])
    assert shifted["sink_score"] == pytest.approx(avg["sink_score"] + 5.0)


# --- the score capture and δ hook, against unmodified HF attention ------------------------------

@pytest.fixture(scope="module")
def tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    config._attn_implementation = "eager"
    return Qwen2ForCausalLM(config).eval()


def test_captured_scores_match_hf(tiny_qwen, monkeypatch):
    import transformers.models.qwen2.modeling_qwen2 as qm

    tokens = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        ref = tiny_qwen(tokens, output_attentions=True)
    monkeypatch.setattr(qm, "eager_attention_forward", pilot.attention)
    pilot.set_plan([], 0.0, 2)
    with torch.no_grad():
        out = tiny_qwen(tokens)
    for layer in range(2):
        ours = torch.softmax(pilot.CAPTURE[layer], -1)
        assert torch.allclose(ours, ref.attentions[layer][:, :, -1], atol=1e-5)
    assert torch.allclose(out.logits, ref.logits, atol=1e-5)


def test_delta_hook(tiny_qwen, monkeypatch):
    import transformers.models.qwen2.modeling_qwen2 as qm

    tokens = torch.randint(0, 64, (1, 20))
    with torch.no_grad():
        ref = tiny_qwen(tokens, output_attentions=True)
    monkeypatch.setattr(qm, "eager_attention_forward", pilot.attention)
    delta = -2.0
    pilot.set_plan([(0, 1), (0, 3)], delta, 1)
    try:
        with torch.no_grad():
            out = tiny_qwen(tokens, output_attentions=True)
    finally:
        pilot.set_plan([], 0.0, 1)
    p = ref.attentions[0][0, :, -1, 0]
    expected = p * math.exp(delta) / (1 - p + p * math.exp(delta))
    got = out.attentions[0][0, :, -1, 0]
    assert torch.allclose(got[[1, 3]], expected[[1, 3]], atol=1e-5)  # targeted heads renormalize
    assert torch.allclose(got[[0, 2]], p[[0, 2]], atol=1e-6)          # others untouched
    # δ acts only at the answer position, so every earlier prediction is unchanged
    assert torch.allclose(out.logits[0, :-1], ref.logits[0, :-1], atol=1e-5)
    assert not torch.allclose(out.logits[0, -1], ref.logits[0, -1], atol=1e-5)


# --- perplexity --------------------------------------------------------------------------------

def test_perplexity_uniform_and_perfect():
    V, chunks = 37, [[1, 2, 3, 4, 5], [6, 7, 8]]
    assert perplexity.perplexity(lambda t: torch.zeros(1, t.shape[1], V), chunks) == pytest.approx(V)

    def oracle(t):
        logits = torch.full((1, t.shape[1], V), -1e4)
        logits[0, torch.arange(t.shape[1] - 1), t[0, 1:]] = 0
        return logits
    assert perplexity.perplexity(oracle, chunks) == pytest.approx(1.0)


# --- statistics --------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fake():
    return fake_data.make(pairs=80)


def test_ci_coverage():
    """95% bootstrap intervals over pairs should contain the true mean ~95% of the time."""
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(300):
        r = stats.bootstrap_mean(rng.normal(0.3, 1, 60), np.arange(60), b=1000, seed=int(rng.integers(1e9)))
        hits += r["lo"] < 0.3 < r["hi"]
    assert 0.90 <= hits / 300 <= 0.985


def test_recovers_planted_interaction(fake):
    results, _, _ = fake
    m = stats.with_baseline(results)
    sel = m[(m.head_set == "retrieval") & (m.control == "none") & (m.delta == -2)]
    planted = fake_data.planted_interaction(-2)
    for family in ["lex", "sem"]:
        for res in [stats.interaction(sel, family, b=2000),
                    stats.matched_interaction(sel, family, b=300),
                    stats.adjusted_interaction(sel, family, b=300)]:
            assert res["lo"] < planted < res["hi"], res["estimate"]


def test_table_verdicts(fake):
    t = stats.interaction_table(fake[0], b=2000)
    at = t.set_index(["head_set", "control", "delta", "family"])
    assert at.loc[("retrieval", "none", -2.0, "lex"), "verdict_20pct"] == "effect"
    assert at.loc[("random_0", "none", -2.0, "lex"), "verdict_20pct"] == "equivalent"
    assert at.loc[("retrieval", "none", -2.0, "lex"), "interference_gap"] > 0


def test_verdict_inconclusive():
    boots = np.random.default_rng(0).normal(0.1, 0.5, 5000)
    res = {"lo": np.quantile(boots, 0.025), "hi": np.quantile(boots, 0.975), "boots": boots}
    assert stats.verdict(res, sesoi=0.2) == "inconclusive"
    assert stats.verdict(res, sesoi=5.0) == "equivalent"


def test_missing_baseline_raises(fake):
    results = fake[0]
    drop = (results.delta == 0) & (results.control == "nonsink")
    with pytest.raises(ValueError):
        stats.with_baseline(results[~drop])


def test_patch_rows_are_not_in_the_sweep(fake):
    m = stats.with_baseline(fake[0])
    assert (m.experiment != "patch").all() and m.delta.notna().all()


def test_patch_effect(fake):
    for family in ["lex", "sem"]:
        r = stats.patch_effect(fake[0], family, b=2000)
        assert r["lo"] < fake_data.PATCH_SHARE < r["hi"], r["share"]


def test_vs_random(fake):
    r = stats.vs_random(fake[0], "lex", -2.0, b=2000)
    assert r["lo"] < fake_data.planted_interaction(-2) < r["hi"]
    assert r["p_rank"] == pytest.approx(1 / (1 + r["n_random"]))


def test_exp1(fake):
    heads = stats.exp1_per_head(fake[1], "lex", b=1000)
    rising = heads[heads["head"].isin([0, 1, 2, 3]) & (heads.layer == 14)]
    assert (rising.lo > 0).all()                     # planted +0.8 in the first half of the heads
    assert (heads.sort_values("diff").iloc[0]["diff"] < 0)  # and a decrease in the last two
    s = stats.exp1_head_set(fake[0], "lex", b=1000)
    assert s["lo"] < 0.5 < s["hi"]


def test_sign_flip_and_bh():
    rng = np.random.default_rng(0)
    assert stats.sign_flip_p(rng.normal(1, 1, 50), b=2000) < 0.01
    assert stats.sign_flip_p(rng.normal(0, 1, 50), b=2000) > 0.05
    # hand-computed BH: p sorted [.01, .02, .03, .5] -> q [.04, .04, .04, .5]
    assert stats.bh([0.03, 0.5, 0.01, 0.02]) == pytest.approx([0.04, 0.5, 0.04, 0.04])


def test_intrusion_rate():
    df = pd.DataFrame({"correct": [True, False, False, False], "intrusion": [False, True, True, False]})
    assert stats.intrusion_rate(df) == pytest.approx(2 / 3)


def test_vs_output_scale(fake):
    r = stats.vs_output_scale(fake[0], "lex", -2.0, b=2000)
    planted = fake_data.planted_interaction(-2)
    assert r["interaction_lo"] < planted < r["interaction_hi"]
    assert abs(r["interaction_scale"]) < 0.3


def test_baseline_overlap_and_coverage(fake):
    results = fake[0]
    o = stats.baseline_overlap(results, "lex")
    assert o["mean_low"] > o["mean_high"] and 0 < o["overlap_coef"] < 1
    far = results.copy()
    far.loc[far.condition == "low", "logit_margin"] += 100
    assert stats.baseline_overlap(far, "lex")["overlap_coef"] == 0
    m = stats.with_baseline(far)
    m = m[(m.head_set == "retrieval") & (m.control == "none") & (m.delta == -2)]
    assert stats.matched_interaction(m, "lex", b=50)["high_covered"] < 0.5


def test_correct_as_metric(fake):
    t = stats.interaction_table(fake[0], "correct", b=500)
    assert t.interaction.between(-1, 1).all()


def test_head_lists(tmp_path, monkeypatch):
    import head_lists
    hs = {"head_sets": {"retrieval": [{"layer": 1, "head": 2}, {"layer": 0, "head": 3}],
                        "needle": [{"layer": 5, "head": 0}]}}
    (tmp_path / "hs.json").write_text(__import__("json").dumps(hs))
    rows = [{"layer": l, "head": h, "pair_id": p, "condition": c, "high_condition": "lex", "split": "calib",
             "sink_rel": (1.0 if (l, h) == (1, 2) else -1.0) * (c == "lex") + 0.01 * p}
            for l, h in [(1, 2), (0, 3)] for p in range(10) for c in ["low", "lex"]]
    pd.DataFrame(rows).to_parquet(tmp_path / "calib.parquet")
    monkeypatch.setattr("sys.argv", ["x", str(tmp_path / "hs.json"), "--out", str(tmp_path / "o"),
                                     "--calib-head-stats", str(tmp_path / "calib.parquet")])
    head_lists.main()
    read = lambda n: __import__("json").loads((tmp_path / "o" / f"{n}.json").read_text())
    assert read("retrieval") == [[0, 3], [1, 2]]
    assert read("sink_rising") == [[1, 2]] and read("sink_falling") == [[0, 3]]


def test_plots_split_by_model(tmp_path, monkeypatch):
    import plots
    results, heads, ppl = fake_data.make(pairs=20)
    other = [d.assign(model="llama-3.2-1b") for d in (results, heads, ppl)]
    for name, a, b in zip(["results", "head_stats", "ppl"], (results, heads, ppl), other):
        pd.concat([a, b]).to_parquet(tmp_path / f"{name}.parquet")
    monkeypatch.setattr("sys.argv", ["x", "--data", str(tmp_path), "--out", str(tmp_path / "figs")])
    monkeypatch.setattr(stats, "B", 200)
    plots.main()
    for model in ["qwen2.5-1.5b", "llama-3.2-1b"]:
        t = pd.read_csv(tmp_path / "figs" / model / "interaction_table.csv")
        assert set(t.model) == {model} and (t.n_pairs == 20).all()
