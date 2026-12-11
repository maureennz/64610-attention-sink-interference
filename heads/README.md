# heads/: attention sinks, retrieval heads, and Experiment 1

Finds each model's sink position(s) and retrieval heads, and runs Experiment 1 (does sink attention in
retrieval heads change under interference?).

| script | does |
|---|---|
| `find_sinks.py` | sink positions → `results/<model>/sinks.json` |
| `retrieval_score.py` | Wu et al. needle-in-a-haystack retrieval scores → `results/<model>/retrieval_scores.json` |
| `exp1_capture.py` | unmodified forward pass (float32, eager attention) on `data/prompts/<model>/{calib,eval}_N8.jsonl`; per-prompt output metrics and per-head attention stats for all heads at the answer position → `runs/<model>/` (gitignored) |
| `select_heads.py` | head sets from calib prompts only → `results/<model>/head_sets.json` |
| `exp1_analyze.py` | eval-split statistics and figures → `results/<model>/exp1/`; results-schema parquet → `runs/<model>/exp1/` |
| `common.py` | model loading (pinned revisions), tokenization, WikiText filler |

## Outputs

`results/<model>/sinks.json`
- `sink_positions`: positions that act as sinks (`[0]` for both models)
- `prepended_special_tokens`: what the tokenizer prepends (Qwen2.5: nothing; Llama 3: `<|begin_of_text|>`).
  Prompts must follow the same convention.
- `per_head_sink_mass`: `[layer][head]` mean attention mass on each sink position
- `content_sink_candidates`: other tokens that attract sink-like attention, if any

`results/<model>/retrieval_scores.json`
- `retrieval_heads`: heads with retrieval score ≥ 0.1, as `{layer, head, score}`
- `top_50`, `scores` (full `[layer][head]` matrix)
- `niah_exact_match` / `niah_token_accuracy`: whether the model solves the needle task

`results/<model>/head_sets.json`: the `retrieval` set (the final lists in `interventions/head_sets/<model>_final.json`),
the `needle` set, 10 size-matched random sets, and per-head type labels.

`results/<model>/exp1/`: `accuracy.csv`, `head_set.csv`, `vs_random.csv`, `per_head.csv`, and per-head figures.

## Running

```bash
module load miniforge/25.11.0-0 && conda activate attn-sink
pip install -r heads/requirements.txt

sbatch heads/run_heads.sbatch qwen2.5-1.5b   # sinks + needle retrieval scores
sbatch heads/run_exp1.sbatch qwen2.5-1.5b 8 interventions/head_sets/qwen2.5-1.5b_final.json
sbatch heads/run_exp1.sbatch llama-3.2-1b 8 interventions/head_sets/llama-3.2-1b_final.json
```

Run from the repo root. `run_exp1.sbatch` runs capture (GPU, about 10 minutes on an L40S), then head selection and
analysis (CPU). Without the third argument, `select_heads.py` uses the older low + nodist list in
`results/<model>/head_scores/scores_low_nodist.json` if present, and otherwise selects heads itself.
Since all heads are saved, a changed head list only needs select + analyze rerun.

Models are loaded by Hugging Face ID at a pinned revision (`common.py`); set `HF_HOME` if your cache is elsewhere.
Llama-3.2-1B is gated and needs approved access and `huggingface-cli login`.

## Results

| | Qwen2.5-1.5B | Llama-3.2-1B |
|---|---|---|
| sink | position 0 (median mass 0.34) | position 0, `<|begin_of_text|>` (median mass 0.55) |
| eval accuracy, lex / low | 73% / 100% | 75.5% / 100% |
| retrieval heads (final) | 18 | 14 |
| needle heads (score ≥ 0.1) | 41 | 40 |
| `sink_rel` change, lex − low | −0.149 [−0.189, −0.109] | +0.055 [+0.017, +0.093] |
| `sink_rel` change, sem − low | −0.114 [−0.148, −0.078] | −0.055 [−0.077, −0.032] |

Changes are retrieval-set averages of paired high − low differences over 200 eval pairs, with 95% bootstrap CIs.

- Qwen heads: L18H1 L19H1 L19H3 L19H4 L19H5 L20H2 L20H3 L20H4 L20H5 L21H6 L21H8 L21H11 L22H7 L23H1 L23H8 L27H6 L27H7 L27H8.
- Llama heads: L10H1 L10H13 L10H14 L10H20 L10H23 L11H4 L11H14 L11H22 L12H2 L12H13 L12H15 L13H31 L14H22 L15H12.
- `results/qwen2.5-1.5b/exp1_lexfirst-random_N8/` holds a run on the default prompts (`--lex-share first`), which showed
  no interference (97–98% accuracy).
