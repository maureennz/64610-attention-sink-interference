# data/ — prompt generator and difficulty calibration (Person A)

Builds the paired key-value binding prompts and picks N. Other parts of the project should only
need the JSONL files in `prompts/<model>/`, never this code.

## Running

```bash
sbatch data/run_calibration.sbatch qwen2.5-1.5b      # calib prompts for N in {4..32} + accuracy table
python data/generate.py --model qwen2.5-1.5b --split eval --pairs 200 --n-records <chosen N>
```

Same environment as `heads/` (no extra packages). `generate.py` only needs the tokenizers, not a GPU.
Use the same `--low-partner` / `--lex-share` settings for eval as for the calibration run.
`prompts/` is gitignored: the files are large and regenerate exactly from the seed.
By default a word is kept only if it is a single token in **both** models' tokenizers, so it needs
access to the gated Llama repo; pass `--vocab-models qwen2.5-1.5b` to skip that, but then Qwen and
Llama prompts will not contain the same records.

### Current prompt sets (2026-11-19)

The Qwen prompts in use, built with a **Qwen-only vocabulary** because Llama access is still pending:

```bash
python data/generate.py --model qwen2.5-1.5b --vocab-models qwen2.5-1.5b --split eval  --pairs 200 --n-records 8 --lex-share mixed --low-partner matched
python data/generate.py --model qwen2.5-1.5b --vocab-models qwen2.5-1.5b --split calib --pairs 200 --n-records 8 --lex-share mixed --low-partner matched
```

- **N = 8** (team choice, from Isabella's calibration run at N ∈ {8, 12}).
- **`--lex-share mixed`** because with `first` (or `second`) the target's other key word is unique in the list,
  so the model matches on that word alone and lexical distractors cause no interference
  (Isabella's calibration grid, `interventions/NOTES.md` on branch `iw-interventions`).
  `mixed` forces the model to match both words of the key.
- **`--low-partner matched`** so `low` lists repeat words exactly as much as `lex` lists do; this rules out list
  repetition as the cause of any lex − low difference.
- **The `sem` condition still has a unique-modifier shortcut** (its distractors keep their own modifiers). Fixing it
  needs a generator change; until then, expect little semantic interference.
- An earlier set used the defaults (`first` / `random`) and gave 97–98% accuracy in every condition. Its Exp 1
  outputs are kept in `heads/results/qwen2.5-1.5b/exp1_lexfirst-random_N8/` for reference.
- **Llama-3.2-1B** uses the same settings and N = 8 (calibration: lex 75% vs low 100%; `data/calibration/llama-3.2-1b/`).
- Filtering the vocabulary with both tokenizers removes no words relative to Qwen alone, so Qwen prompts are the same either way.
- Each file has 1200 prompts: 200 pairs per family × (low, lex/sem, nodist). Target slots are balanced.
- Once someone has Llama access, regenerate both splits with the default `--vocab-models` (both tokenizers) and
  rerun anything computed on these files: the records will change. The `vocab_models` field tells the versions apart.
  Isabella's calibration prompts were built with both tokenizers, so they don't hold the same records as these.

## Prompt layout

```
[BOS if the tokenizer adds one] <fixed prefix> <filler> <record 0> <filler> ... <record N-1> <filler>

Question: What is the code for blue falcon?
Answer: The code for blue falcon is
```

- Record: ` The code for {modifier} {noun} is {value}.` Keys are always 2 tokens, values 1 token.
- Every prompt is exactly `--context-len` tokens (default 1000) and starts with the same prefix,
  so position 0 holds the same token in every prompt.
- The next token after the prompt is the value token itself (same id as inside the record).
- Filler is WikiText (same cleaning as `heads/`), excluding any sentence that contains a key or
  value token of that prompt.

## Conditions and pairing

| condition | distractor keys |
|---|---|
| `low` | no shared token, noun from a different category than the target |
| `lex` | the `low` key with one word replaced by the target's (`--lex-share first`: `blue fox` vs `blue falcon`) |
| `sem` | the `low` key with the noun replaced by one from the target's category |
| `nodist` | none: distractor records are replaced by filler of the same length |

A pair is `low` + one of `lex`/`sem` + `nodist`, sharing a `pair_id`. Within a pair the prefix,
filler, target record, values, question and all positions are identical; `low` and `lex`/`sem`
differ in exactly one token per distractor. `lex` and `sem` pairs are separate pairs with their
own `low` partner. Target slots are balanced within each condition.

`--low-partner` sets how the `low` list is built:
- `random` (default, as in the proposal): unrelated keys, all words distinct.
- `matched`: the `low` list repeats the way its high partner does. For `lex`, the distractors share
  one unrelated word where the lex list shares the target's (`cold ham, cold pie` vs
  `broken ham, broken pie` for target `broken thief`). For `sem`, the low nouns all come from one
  other category. This separates similarity to the target from repetition within the list.

## Schema (one JSON object per line)

Agreed fields: `pair_id`, `condition`, `model`, `text`, `tokens`, `target_value_id`,
`distractor_value_ids`, `key_positions`, `value_positions`, `target_slot`, `split`.

Added fields:

| field | meaning |
|---|---|
| `N` | records in this prompt (1 for `nodist`) |
| `reference_N`, `reference_target_slot` | N and target slot of the pair's full prompts (differs from `N`/`target_slot` only on `nodist`) |
| `keys`, `values` | the records as words, in record order (for reading and debugging) |
| `revision` | pinned model revision the tokenizer came from |
| `high_condition` | `lex` or `sem`: which kind of pair this row belongs to (also set on `low`/`nodist` rows) |
| `answer_position` | last token; the model's prediction here is the answer |
| `question_key_positions` | the target key's two occurrences in the question and answer prefix |
| `record_spans` | `[start, end)` of each record; with `question_start`, everything else after the prefix is filler |
| `question_start` | first token of `\n\nQuestion:` |
| `sink_positions` | copied from `heads/results/<model>/sinks.json` |
| `vocab_models` | tokenizers the word pools were filtered against (`--vocab-models`); prompts with different values hold different records |

Things to know:
- Feed `tokens` to the model, not `text`. Re-tokenizing `text` is not guaranteed to give the same ids.
- Position lists are in record order; index them with `target_slot`.
- `nodist` rows keep the pair's `distractor_value_ids` even though those values are not in the
  context, so the logit margin uses the same candidates as the rest of the pair. Its positions
  equal the target's positions in the paired prompts.
- `calib` pair_ids start at 1,000,000 so they never collide with `eval` ids.

## Calibration

`calibrate.py` runs the unmodified model on `prompts/<model>/calib_N*.jsonl`. It loads the pinned
checkpoint with plain Hugging Face (`AutoModelForCausalLM`, float32), not the TransformerLens
loader in `heads/`: baseline logits need no hooks, and this keeps calibration independent of the
other pipelines. Outputs in `calibration/<model>/`:

- `predictions_N<N>.jsonl`: one row per prompt with results-schema columns (`logit_target`,
  `logit_best_distractor`, `logit_margin`, `logodds_target`, `pred_value_id`, `correct`,
  `intrusion`, `delta: 0`, `control: none`). Read with `pd.read_json(path, lines=True)`.
- `summary.json`: per N, family and condition: accuracy (argmax over the whole vocabulary),
  `candidate_accuracy` (argmax over the record values), intrusion rate, mean logit margin; plus
  `recommended_N`.

An N is eligible for a family if its lex/sem accuracy is 60-85% **and** at least 10 points below
that family's own `low` prompts (`--min-gap`). `recommended_N.common` is the N eligible for both
families that is closest to the middle of the band; `lex` / `sem` give the per-family choice; `null`
means no N qualified. If accuracy is low but `candidate_accuracy` is high and intrusions are rare,
the errors are formatting (the model starting with some other token), not interference.

If no N qualifies, the other difficulty knobs are `--lex-share second|mixed`, `--low-partner` and
`--context-len`.
