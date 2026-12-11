# analysis/

Per-prompt metrics, paired bootstrap statistics, figures, perplexity and tests.

```bash
pip install -r analysis/requirements.txt                                          # on top of heads/requirements.txt
python analysis/fake_data.py --out analysis/fake                                  # schema-correct fake tables
python analysis/plots.py --data analysis/fake --out analysis/figs --placeholder   # figures + CSV tables
python analysis/pilot.py --out analysis/pilot_out --pairs 8 --deltas neginf -2 2  # small real run (HF eager)
cd analysis && python -m pytest -q
```

| file | contents |
|---|---|
| `metrics.py` | per-prompt output and attention metrics at the answer position |
| `stats.py` | Δ, Δ_interaction, bootstrap CIs, ceiling/floor checks, equivalence verdicts, Exp 1 tests |
| `plots.py` | all figures and CSV tables from `results` / `head_stats` / `ppl` parquet files |
| `perplexity.py` | WikiText-2 perplexity under an intervention |
| `head_lists.py` | writes a head selection as `[layer, head]` lists (`head_lists/<model>/`) |
| `fake_data.py` | fake tables with a planted interaction, for testing the pipeline |
| `pilot.py` | small HF-eager implementation of the δ hook and score capture |
| `test_analysis.py` | unit tests |

## Metrics

```python
from metrics import output_metrics, punct_positions, region_masks, attention_metrics, prefix_len

out = output_metrics(logits[-1], row["target_value_id"], row["distractor_value_ids"])
masks = region_masks(row, punct_positions(row["tokens"], tok), prefix_len(tok))
avg, per_head = attention_metrics(scores, row, masks)
```

`scores` are the selected heads' pre-softmax attention scores from the answer position, after the
1/√d scaling and after δ is added. `avg` goes into `results`, `per_head` into `head_stats`.

| column | definition |
|---|---|
| `logit_margin` | target logit − best distractor-value logit |
| `logodds_target` | log p/(1−p) of the target, softmax restricted to the record values |
| `correct` | argmax over the full vocabulary is the target |
| `intrusion` | argmax is another record's value; rate = intrusions / errors |
| `qk_margin` | score to target value token − max score to a distractor value token (NaN for `nodist`) |
| `sink_score` | pre-softmax score to the sink (logsumexp if several sink positions) |
| `sink_mass` | attention weight on the sink |
| `sink_rel` | log(sink_mass / non-sink mass); unchanged when all scores at the query shift together |
| `attn_target`, `attn_distractors` | weight on the target value token / sum over distractor value tokens |
| `attn_punct` | weight on punctuation/whitespace-only tokens, excluding the above |
| `attn_filler` | weight on non-punctuation filler |
| `attn_other` | everything else (prefix, rest of the records, question); the six parts sum to 1 |

QK margin and `attn_target` use the value token: retrieval heads attend far more to it than to the
key tokens, and its QK margin tracks the logit margin best.

Results tables need `high_condition` so `low` rows can be assigned to a family. Patching rows have
`experiment="patch"`, `delta=NaN`, `control="none"` and `condition` = the high condition; they are
compared with the δ=0 rows of the same head set.

## Statistics

- Δ = metric(δ) − metric(δ=0), joined on prompt and (`experiment`, `head_set`, `control`).
- Δ_interaction = mean over pairs of Δ(high) − Δ(low), per family; 95% percentile bootstrap over
  `pair_id` (10k resamples).
- Ceiling/floor checks (Loftus 1978): repeat on `logodds_target`; baseline-matched (quantile bins of
  the δ=0 margin, low reweighted to the high distribution); baseline-adjusted (OLS Δ ~ high + baseline).
  `baseline_overlap` reports how well the δ=0 high and low distributions overlap.
- Verdict: `effect` if the 95% CI excludes 0; `equivalent` if the 90% CI lies within ±SESOI, where
  SESOI = 10/20/30% of the δ=0 interference gap (mean margin low − high); else `inconclusive`.
- `vs_random`: per pair, retrieval Δ_interaction minus the mean over random head sets, bootstrapped;
  plus a rank p-value (bounded below by 1/(K+1)).
- `vs_output_scale`: sink intervention minus output scaling at each δ; near 0 means the sink acts as
  a gain on the heads' output.
- `patch_effect`: share of the low − high margin gap closed, E[M_patch − M_high] / E[M_low − M_high].
- Exp 1 (`exp1_per_head`, `exp1_head_set`): paired metric(high) − metric(low) at δ=0, per head
  (sign-flip p-value, Benjamini–Hochberg q-value) and averaged over the head set.

`plots.py` writes every figure plus `interaction_table.csv` (also for `logodds_target` and
`correct`), `baseline_overlap.csv`, `vs_output_scale.csv`, `vs_random.csv`, `patch.csv`,
`exp1_head_set.csv` and `exp1_per_head.csv`, one subdirectory per model when there are several.
