# analysis/ — metrics, statistics, figures (Person B)

```bash
pip install -r analysis/requirements.txt
python analysis/pilot.py --out analysis/pilot_out --pairs 8 --deltas neginf -2 2   # small real run (HF, no TL)
python analysis/fake_data.py --out analysis/fake                      # schema-correct fake tables
python analysis/plots.py --data analysis/fake --out analysis/figs --placeholder    # figures + CSV tables
cd analysis && pytest -q
```

## For whoever runs the model (`metrics.py`, `perplexity.py`)

Per prompt, at the answer position:

```python
from metrics import output_metrics, punct_positions, region_masks, attention_metrics, prefix_len

out = output_metrics(logits[-1], row["target_value_id"], row["distractor_value_ids"])
masks = region_masks(row, punct_positions(row["tokens"], tok), prefix_len(tok))  # once per prompt
avg, per_head = attention_metrics(scores, row, masks)  # scores: [heads, seq] pre-softmax, with δ
```

`scores` are the selected heads' attention logits from the answer position, after the 1/√d scaling
and after δ is added (as the softmax sees them). `avg` goes into `results`, `per_head` into `head_stats`.

Perplexity: `ppl_row(model, head_set, control, delta, logits_fn, wikitext_chunks(tok))`, where
`logits_fn` runs the model with δ applied at **every** query position.

## Definitions

| column | definition |
|---|---|
| `logit_margin` | target logit − best distractor-value logit |
| `logodds_target` | log p/(1−p) of the target, softmax restricted to the record values |
| `correct` | argmax over the full vocabulary is the target |
| `intrusion` | argmax is another record's value; rate = intrusions / errors |
| `qk_margin` | score to target value token − max score to a distractor value token (NaN for `nodist`) |
| `sink_score` | pre-softmax score to the sink (logsumexp if several sink positions) |
| `sink_mass` | attention weight on the sink |
| `sink_rel` | log(sink_mass / non-sink mass); unlike `sink_score`, unchanged when all scores at the query shift together. Main Exp 1 measure |
| `attn_target`, `attn_distractors` | weight on the target value token / sum over distractor value tokens |
| `attn_punct` | weight on tokens that are only punctuation/whitespace, excluding the above |
| `attn_filler` | weight on non-punctuation filler |
| `attn_other` | everything else (prefix, rest of the records, question); the six parts sum to 1 |

QK margin and `attn_target` use the value token because a pilot on Qwen2.5-1.5B (40 calib prompts,
N=16) showed retrieval heads put ~0.17 of their attention on it vs ≤0.01 on the key tokens, and
its QK margin tracks the logit margin best (r = 0.77 vs 0.66 for the last key token).

Results tables need `high_condition` (as in `data/`) so `low` rows can be assigned to a family.

Patching rows (matched sink-weight patching) go in `results` with `experiment="patch"`,
`delta=NaN`, `control="none"`, the head set patched, and `condition` = the high condition. Their
unpatched comparison is the δ=0 rows of the same head set.

`pilot.py` is a stand-in for the real runner (HF eager attention, δ on the sink score at the answer
position) so the analysis can run on real outputs; it is not the experiment's implementation.

## Statistics (`stats.py`)

- Δ = metric(δ) − metric(δ=0), joined on prompt and (`experiment`, `head_set`, `control`). Every
  config needs its own δ=0 rows.
- Δ_interaction = mean over pairs of Δ(high) − Δ(low), per family; 95% percentile bootstrap over
  `pair_id` (10k resamples).
- Ceiling/floor (Loftus 1978: interactions between conditions with different baselines can be
  scale artifacts): repeat on `logodds_target`; baseline-matched (quantile bins of the δ=0 margin,
  low reweighted to the high distribution); baseline-adjusted (OLS Δ ~ high + baseline).
- Verdict: `effect` if the 95% CI excludes 0; `equivalent` if the 90% CI lies within ±SESOI, where
  SESOI = 20% (also 10%, 30%) of the δ=0 interference gap (mean margin low − high); else `inconclusive`.
- Retrieval vs random heads (`vs_random`): per pair, retrieval Δ_interaction minus the mean over the
  random sets, bootstrapped (primary); plus the rank p-value. The rank p-value can't go below
  1/(K+1), so with K = 10 random sets it is never below 0.09; it needs K ≥ 19 to reach 0.05.
- Patching (`patch_effect`): share of the low − high margin gap closed, E[M_patch − M_high] / E[M_low − M_high].
- Exp 1 (`exp1_per_head`, `exp1_head_set`): paired metric(high) − metric(low) at δ=0 (default `sink_rel`),
  per head and averaged over the head set. Per head: sign-flip p-value and Benjamini–Hochberg q-value
  across heads (`sign_flip_p`, `bh`). `plots.py --exp1-metric` picks the metric in the figure; the CSVs
  cover all three.

- Baseline overlap (`baseline_overlap`): how much the δ=0 high and low distributions overlap. The
  baseline-matched estimate only uses bins with both; `high_covered` in its result says what share of
  high prompts that is. Low overlap means the matched estimate rests on few prompts.
- Sink vs output scaling (`vs_output_scale`): paired δ minus `output_scale` at each δ, for Δ(high) and
  Δ_interaction. Near 0 means the sink only acts as a gain on the heads' output.
- `interaction_table.csv` repeats the table for `logodds_target` and `correct`.

## Head lists

`head_lists.py` turns the agreed head selection (`heads/results/<model>/head_scores/scores_low_nodist.json`,
plus `--needle retrieval_scores.json`) into plain lists for `interventions/run.py --heads`, so Exp 1 and Exp 2 use the
same heads. Committed: `head_lists/qwen2.5-1.5b/` (23 retrieval, 41 needle) and `head_lists/llama-3.2-1b/` (10, 40).
With `--calib-head-stats` it also writes `sink_rising` / `sink_falling` (sign of each head's calib lex `sink_rel`
change). Make layer-matched random sets from `retrieval.json` with `interventions/heads.py --n-random 20`.

`plots.py` writes every figure plus `baseline_overlap.csv`, `vs_output_scale.csv`, `interaction_table.csv`, `vs_random.csv`, `patch.csv`,
`exp1_head_set.csv`, `exp1_per_head.csv`. Primary test: Qwen, retrieval heads, control none, δ = −2,
Δ_interaction on `logit_margin` for lex; everything else is secondary.
