# Attention Sinks and Interference in In-Context Retrieval

Anne Christiono, Peyton Li, Maureen Zhang, Isabella Wu. Final project for MIT 6.4610 (Natural Language Processing).

When a prompt contains several similar records, a language model can retrieve the wrong one even though the correct
answer is in its context. This project asks whether attention sinks (positions such as the first token that receive a
large share of attention regardless of content) contribute to or mitigate this retrieval interference. We study
Qwen2.5-1.5B and Llama-3.2-1B on controlled key-value retrieval prompts and ask two questions:

1. **Sink adaptivity:** do retrieval heads change how much attention they give the sink as competing records become
   more similar to the target?
2. **Causal effect:** does weakening or strengthening the sink help or hurt retrieval, and does the effect depend on
   distractor similarity?

## Main findings

- Lexical interference lowers accuracy from about 100% to 73% (Qwen) and 75.5% (Llama). Retrieval heads move attention
  from the target value to the distractor values, while their attention to the sink changes by about one percentage
  point.
- Weakening or removing the sink in the retrieval heads changes accuracy by at most one percentage point and has no
  meaningful similarity-dependent effect (equivalence tests within 10% of the interference gap).
- Strengthening the sink lowers accuracy on all prompt types. Scaling the heads' output by the same factor, without
  changing attention, reproduces 86-97% of this effect, so the sink acts mainly as a gain on head output.
- Removing attention to the distractor values with the same intervention restores lexical accuracy to 95-97.5%.

## Task

Each prompt is 1,000 tokens of WikiText-2 filler containing N = 8 records of the form
`The code for blue falcon is harbor.`, followed by a query such as `The code for blue falcon is`. Prompts come in
matched pairs that share filler, record positions, values and target and differ only in the distractor keys:

- **Lexical:** distractors share one word with the target key (`blue fox`, `red falcon`).
- **Semantic:** distractors share the target's modifier and take a noun from the same category (`blue heron`).
- **Low-similarity twin:** the shared words are replaced so the distractors no longer resemble the target.
- **No distractor:** the distractor records are replaced with filler.

The intervention adds a bias δ to the sink's pre-softmax attention score at the answer position in the selected
retrieval heads, which rescales the sink weight and renormalizes all other weights in proportion.

## Repository layout

| Directory | Contents |
| --- | --- |
| `data/` | Prompt generator (`generate.py`), vocabulary, and the calibration used to choose N. |
| `heads/` | Sink identification, needle-in-a-haystack retrieval scores, head selection, and the sink adaptivity experiment (RQ1). |
| `interventions/` | Attention hooks for the δ intervention, the experiment runner and controls (RQ2), task-based head selection and masking, analysis scripts, final head sets, result summaries and figures. |
| `analysis/` | Metrics, paired bootstrap statistics, equivalence tests, plots, perplexity, and unit tests. |

Each directory has its own README with details.

## Setup

```bash
pip install -r heads/requirements.txt -r analysis/requirements.txt
```

TransformerLens 4.x is required. Llama-3.2-1B is gated on Hugging Face, so set `HF_TOKEN` with access to it.
All experiments ran in float32 on a single NVIDIA L40S (48 GB); the `.sbatch` files are the SLURM jobs used on the
MIT Engaging cluster.

## Reproducing the experiments

Run from the repository root. Prompt files are not committed; they regenerate exactly from the seed.

```bash
# 1. Prompts (repeat with --split calib for the calibration set)
python data/generate.py --model qwen2.5-1.5b --split eval --n-records 8 --pairs 200 \
    --lex-share mixed --low-partner matched --sem-share-modifier

# 2. Sinks and needle-based retrieval heads
sbatch heads/run_heads.sbatch qwen2.5-1.5b

# 3. Sink adaptivity (RQ1) on the final retrieval heads
sbatch heads/run_exp1.sbatch qwen2.5-1.5b 8 interventions/head_sets/qwen2.5-1.5b_final.json

# 4. Sink interventions and controls (RQ2)
sbatch interventions/run_exp.sbatch --model qwen2.5-1.5b \
    --prompts data/prompts/qwen2.5-1.5b/eval_N8.jsonl \
    --heads interventions/head_sets/qwen2.5-1.5b_final.json \
    --out interventions/results/final_exp2_qwen2.5-1.5b
```

Replace `qwen2.5-1.5b` with `llama-3.2-1b` for the second model. The final retrieval head sets are in
`interventions/head_sets/*_final.json`, result summaries in `interventions/results/` and `heads/results/`, and the
paper figures in `interventions/figures/` (regenerate with `interventions/figures/make_figures.py`).

Unit tests:

```bash
cd analysis && python -m pytest -q
cd interventions && python -m pytest -q test_hooks.py
```

## License

MIT. See `LICENSE`.
