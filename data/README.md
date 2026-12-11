# data/: prompt generator and difficulty calibration

Builds the paired key-value retrieval prompts and picks the number of records N.

## Running

From the repository root:

```bash
# Calibration prompts for a grid of N, plus unmodified accuracy on each
sbatch data/run_calibration.sbatch qwen2.5-1.5b

# Final prompts (N = 8 for both models; repeat with --split calib)
python data/generate.py --model qwen2.5-1.5b --split eval --pairs 200 --n-records 8 \
    --lex-share mixed --low-partner matched --sem-share-modifier
```

`generate.py` needs only the tokenizers, not a GPU. By default a word is kept only if it is a
single token in both models' tokenizers (this needs access to the gated Llama repo; the filtering
removes no words relative to Qwen alone). Output goes to `prompts/<model>/<split>_N<N>.jsonl`,
which is gitignored and regenerates exactly from the seed.

## Prompt layout

```
[BOS if the tokenizer adds one] <prefix> <filler> <record 0> <filler> ... <record N-1> <filler>

Question: What is the code for blue falcon?
Answer: The code for blue falcon is
```

- Record: ` The code for {modifier} {noun} is {value}.` Keys are 2 tokens, values 1 token.
- Every prompt is exactly `--context-len` tokens (default 1000); the next token is the value id
  itself, the same id as inside the record.
- Filler is WikiText-2, excluding sentences that contain any key or value token of the pair.

## Conditions and pairing

| condition | distractor keys |
|---|---|
| `low` | no shared token, noun from a different category than the target |
| `lex` | the `low` key with one word replaced by the target's |
| `sem` | the `low` key with the noun replaced by one from the target's category |
| `nodist` | none: distractor records are replaced by filler of the same length |

A pair is `low` + `lex`/`sem` + `nodist`, sharing a `pair_id`. Within a pair the prefix, filler,
target record, values, question and positions are identical; `low` and `lex`/`sem` differ only in
the distractor keys. Target slots are balanced.

- `--lex-share first|second|mixed`: which target word the lex distractors share. With `mixed`,
  half share each, so neither target word alone identifies the target.
- `--low-partner random|matched`: with `matched`, the `low` list repeats words as much as its
  high partner (for `sem`, low nouns all come from one other category), ruling out list
  repetition as the cause of a lex/sem vs low difference.
- `--sem-share-modifier`: in sem pairs every distractor takes the target's modifier, so the
  noun's category is the only cue separating `sem` from `low`.

## Schema (one JSON object per line)

| field | meaning |
|---|---|
| `pair_id`, `condition`, `high_condition` | pair, condition, and which kind of pair (`lex`/`sem`) the row belongs to |
| `model`, `revision`, `split`, `vocab_models` | tokenizer, pinned revision, split, tokenizers used to filter the vocabulary |
| `N`, `reference_N` | records in this prompt (1 for `nodist`) and in the pair's full prompts |
| `keys`, `values` | the records as words, in record order |
| `text`, `tokens` | decoded prompt and the token ids to feed the model |
| `target_value_id`, `distractor_value_ids` | answer id and the other record values' ids |
| `key_positions`, `value_positions`, `record_spans` | per record, in record order |
| `target_slot`, `reference_target_slot` | index of the target record in this prompt / in the full prompts |
| `question_start`, `question_key_positions` | start of `\n\nQuestion:` and the target key's two occurrences after it |
| `answer_position` | last token; the prediction here is the answer |
| `sink_positions` | from `heads/results/<model>/sinks.json` |

- Feed `tokens`, not `text`: re-tokenizing `text` may give different ids.
- `nodist` rows keep the pair's `distractor_value_ids` so the logit margin uses the same candidates.
- `calib` pair_ids start at 1,000,000 so they never collide with `eval` ids.

## Calibration

`calibrate.py` runs the unmodified model (Hugging Face, float32) on `prompts/<model>/calib_N*.jsonl`
and writes to `calibration/<model>/`:

- `predictions_N<N>.jsonl`: one row per prompt (`logit_target`, `logit_margin`, `logodds_target`,
  `pred_value_id`, `correct`, `intrusion`, ...).
- `summary.json`: per N, family and condition: accuracy, `candidate_accuracy` (argmax over the
  record values only), intrusion rate, mean logit margin; plus `recommended_N`.

An N is eligible for a family if its lex/sem accuracy is 60-85% and at least `--min-gap` (default
10 points) below that family's `low` prompts. `recommended_N.common` is the N eligible for both
families closest to the middle of the band; `null` means none qualified.
