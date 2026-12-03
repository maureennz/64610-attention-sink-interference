# heads/ — retrieval heads and attention sinks (Person C)

Finds the retrieval heads and the sink position(s) for each model. **Full methodology (every setting, for the paper): [`METHODOLOGY.md`](METHODOLOGY.md).** Other parts of the project
should only need the JSON outputs in `results/<model>/`, never this code.

## Outputs (committed)

`results/<model>/retrieval_scores.json`
- `retrieval_heads`: heads with Wu et al. retrieval score ≥ `threshold` (0.1), sorted, as `{layer, head, score}`
- `top_50`: the 50 highest-scoring heads, in case the threshold leaves too few
- `scores`: full `[layer][head]` matrix
- `niah_exact_match` / `niah_token_accuracy`: sanity check that the model actually solves the needle task

`results/<model>/sinks.json`
- `sink_positions`: token positions that act as sinks (expected: `[0]`)
- `prepended_special_tokens`: what the tokenizer puts at the start (Qwen2.5: nothing, Llama 3: `<|begin_of_text|>`).
  **Use the same convention when building prompts**, or the sink may land somewhere else.
- `per_head_sink_mass`: `[layer][head]` mean attention mass on each sink position (baseline for interventions)
- `content_sink_candidates`: tokens that also attract sink-like attention (e.g. newlines), if any

## Methods

**Retrieval score** (Wu et al. 2024): needle-in-a-haystack over WikiText filler, 3 context lengths
(500/1000/2000) × 11 depths × 4 reps. A head copy-pastes an answer token when the model predicts it
correctly, the head's top-1 attention is inside the needle value, and the attended token is the one
being produced. Score = fraction of answer tokens copy-pasted, averaged over samples. The answer is
teacher-forced instead of generated, which matches the generation-time check on every correct step.

**Sinks (median-mass)**: on 64 random WikiText chunks of 1024 tokens, compute each head's mean
attention from late queries (second half) to each early key (first half); take the median across all
heads per position; flag positions above τ = 0.1. A position is a sink if it is flagged in ≥ 90% of
chunks. Because the chunks start at random places, a sink at position 0 is positional, not tied to a
specific token.

Loading uses TransformerLens with no weight processing, so attention scores equal the HF model's.

## Running

```bash
module load miniforge/25.11.0-0 && conda activate attn-sink
pip install -r heads/requirements.txt
sbatch heads/run_heads.sbatch qwen2.5-1.5b   # from the repo root; log goes to slurm-heads-<jobid>.out
```

Models are loaded by Hugging Face ID with a pinned revision (`common.py`), so set `HF_HOME` if your
cache isn't in the default location. Llama-3.2-1B is gated: request access on its HF page and run
`huggingface-cli login`.

## Experiment 1: does the sink rise under interference?

```bash
sbatch heads/run_exp1.sbatch qwen2.5-1.5b 8   # capture (GPU) -> select_heads (calib) -> analyze (eval)
```

On 2026-11-19 jobs on node3006, node3511 and node4200 hung in filesystem I/O before Python started, so add
`--exclude=node3006,node3511,node4200` if that happens. A full run takes about 10 minutes on an L40S.

| script | does |
|---|---|
| `exp1_capture.py` | unmodified forward pass (δ = 0, float32, eager attention) on `data/prompts/<model>/{calib,eval}_N8.jsonl`; saves per-prompt output metrics and per-head attention stats for **all** heads at the answer position to `runs/<model>/` (gitignored) |
| `select_heads.py` | picks the head sets from **calib** prompts only → `results/<model>/head_sets.json` |
| `exp1_analyze.py` | eval-split statistics → `results/<model>/exp1/*.csv` + figures; also writes results-schema `results.parquet` / `head_stats.parquet` to `runs/<model>/exp1/` for `analysis/` |

### Decisions and assumptions (2026-11-19, made without team sign-off; revisit if anyone objects)

- **Main retrieval set = task copy score ≥ 0.5.** Score = fraction of correctly answered calib `low` and
  `nodist` prompts on which the head's strongest key is the target value token. This is Wu et al.'s
  copy-paste rule for one single-token answer. Reason: Maureen's and Isabella's checks showed the needle
  list doesn't transfer to our prompts. The 0.5 cutoff is a judgment call, fixed before looking at eval.
  Hard (`lex`/`sem`) prompts are excluded so selection can't depend on behaviour under interference.
- **Secondary set = the needle list** (`retrieval_scores.json`, score ≥ 0.1), to show the two definitions differ.
  The planned primary test (δ = −2, retrieval heads, lexical) should also be reported on it,
  since the plan defined retrieval heads by Wu et al. scores.
- **Head types are fixed on calib, tested on eval.** A retrieval head is "sink-parking" if, on calib lex/sem pairs,
  its sink_mass rises more than its attention to distractor values (paired high − low), otherwise
  "distractor-captured". Testing uses continuous measures, not argmax.
- **Random comparison:** `head_sets.json` stores 10 random sets (`random_0..9`, the main set's size, seed 0) for Exp 2.
  The Exp 1 rank test instead draws 1,000 random sets matched in size to each tested set (9, 11, 20 or 41 heads)
  from all heads outside it, since all 336 heads were saved. A rise only means something if it beats random heads.
- **Metrics:** `sink_score` (raw pre-softmax, as planned), plus `sink_rel` = lse(sink) − lse(rest)
  = logit(sink_mass), which a uniform shift of all scores at the query can't move, plus `sink_mass`.
  Attention to records uses the **value token** (agreed with Maureen).
- **Inference:** paired high − low differences per pair; 95% bootstrap CIs over pairs (`analysis/stats.py`);
  two-sided sign-flip p-values; Benjamini–Hochberg q-values across heads within each (set, family, metric).
- **Data:** N = 8, 200 eval pairs per family; prompts use a Qwen-only vocabulary until Llama access arrives
  (see `data/README.md`). Everything here must be rerun after that regeneration.

### Results: Qwen2.5-1.5B, N = 8, `--lex-share mixed --low-partner matched`, eval split (2026-11-19)

Full tables are in `results/qwen2.5-1.5b/exp1/`. Changes are paired high − low means, 200 pairs per family, 95% CIs over pairs.
An earlier run on the default prompts (`first` / `random`), which gave 97–98% accuracy and no interference,
is kept in `results/qwen2.5-1.5b/exp1_lexfirst-random_N8/`.

- **Lexical interference is real.** lex accuracy is 73% vs 100% on low; 25.5% of lex prompts return a distractor's value;
  mean logit margin is 1.76 vs 7.15. sem is still near ceiling (96.5% vs 98.5%) because of the unique-modifier
  shortcut (see `data/README.md`).
- **22 heads pass the selection rule**, the same core as before plus L25H4 and L27H2; 11 of the 41 needle heads score below 0.1.
- **On average, the sink does not rise under lexical interference; it falls slightly.** Retrieval-set `sink_rel` changes by
  −0.12 [−0.16, −0.09], and `sink_mass` by −0.008 [−0.011, −0.005]. That's more than the average random head set
  (gap −0.09 [−0.13, −0.06]), but 5.6% of size-matched random sets fall at least as much (rank p = 0.056).
  The needle set falls more than random sets (p = 0.001).
- **Heads split by direction, and the split replicates.** On eval, 15 of 22 retrieval heads lower their sink weight
  significantly; most strongly L19H3 (−0.82), L20H3 and L23H1. These heads shift attention to distractor values.
  5 heads raise it: L19H1 (+0.87), L20H4 (+0.63), L21H5, L22H7 and L14H3. The direction on calib lex pairs
  predicts the eval direction for 22 of 22 heads (rank correlation 0.96).
  L20H4, L21H5 and L22H7 are on Isabella's sink-parking list; L21H6, L21H11 and L20H5, also on it, fall here.
- **The planned head-type labels didn't work on these prompts.** The rule (sink_mass rise vs distractor-attention rise,
  pooled over lex and sem calib pairs) labels all 22 heads distractor-captured, so the type split is empty.
  A rule based on the direction of the calib lex `sink_rel` change would give the 5 rising heads above.
  It still uses calib data only, but it would be a change made after seeing these results and must be reported as such.
- **Semantic:** `sink_rel` falls (−0.086 [−0.11, −0.06], below random sets, p = 0.001), but there is little behavioral
  interference to explain.
- **Raw `sink_score` is unreliable as a set average.** Some random heads move by more than 1 logit, so raw-score
  comparisons against random sets are uninformative (rank p 0.48–0.60). Use `sink_rel`. The figures (`exp1_*.png`) still
  plot raw `sink_score`.

## Shared head-selection rule and Llama (2026-12-03)

Agreed rule (with Isabella): a head is selected if, on the N = 8 calibration prompts (`mixed` + `matched`),
using only `low` and `nodist` prompts the model answers correctly, its strongest attention at the answer position falls on
the target value in more than 50% of prompts. The set must also pass Isabella's masking test against 20 random head sets.
Scores come from `interventions/select_heads.py --conditions low nodist --threshold 0.5` (branch `iw-interventions`)
on 100 calib pairs, plus `--half 0/1` for stability. The outputs are copied to `results/<model>/head_scores/`.

| | Qwen2.5-1.5B | Llama-3.2-1B |
|---|---|---|
| sink | position 0 (median mass 0.34) | position 0, `<|begin_of_text|>` (median mass 0.55) |
| calibration at N = 8 (lex / low) | 71% / 99% | 75% / 100% (`data/calibration/llama-3.2-1b/`) |
| heads selected (> 0.5) | 23 | 10 |
| selected in both random halves | 22 (borderline: L20H9, L14H4, L27H0) | 9 (borderline: L15H12) |
| split-half rank correlation of scores | 0.93 | 0.96 |
| needle-task heads (≥ 0.1) scoring < 0.1 here | 11 of 41 | 16 of 40 |

- Qwen's 23 = the earlier 22 (`head_sets.json`) plus L20H9 (score 0.5025). Versus Isabella's earlier 16 (N = 16, low + lex + sem):
  15 shared; L19H4 drops (0.27 here).
- Llama's heads: L12H13, L12H15, L10H23, L12H2, L10H1, L13H31, L14H22, L10H20, L15H12, L10H14. A top-16 cut would reach scores of 0.29,
  so a fixed head count doesn't work across models.
- Filtering the vocabulary with Llama's tokenizer removes no words, so Qwen prompts are identical with the Qwen-only and the shared vocabulary.
- Llama's revision is pinned in `common.py` (`4e20de36…`).
