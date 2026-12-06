"""Paired key-value binding prompts (Person A).

Each prompt is: fixed prefix, N records ("The code for blue falcon is harbor.") spread through
WikiText filler, then a question about one record. Prompts come in pairs that share everything
except the distractor keys:
  low     distractor keys share no token and no category with the target key
          (--low-partner matched: they also repeat among themselves the way the high keys do)
  lex     distractor keys share one token with the target key
  sem     distractor keys share the target noun's category, but no token
  nodist  the pair's target record alone; distractor records are replaced by filler
Every pair is (low, lex, nodist) or (low, sem, nodist), joined on pair_id.

Prompts are built by concatenating token ids, so `tokens` is what the model must be fed and every
stored position is exact. `text` is only the decoded form for reading.

Usage (from the repo root):
  python data/generate.py --model qwen2.5-1.5b --split calib --pairs 100 --n-records 4 8 12 16 24 32
  python data/generate.py --model qwen2.5-1.5b --split eval --pairs 200 --n-records <chosen N>
"""
import argparse
import json
import random
import sys
from pathlib import Path

# heads/common.py pins the models and fixes the BOS and filler conventions; reusing it keeps the
# sink at the position Person C measured.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "heads"))
from common import MODELS, bos_ids, encode, load_filler_sentences  # noqa: E402


class Vocabulary:
    """Word pools restricted to words that are one token (with a leading space) in every tokenizer."""

    def __init__(self, path, tokenizers):
        raw = json.loads(Path(path).read_text())

        def single_token(words):
            return [w for w in words if all(len(encode(t, " " + w)) == 1 for t in tokenizers)]

        self.modifiers = single_token(raw["modifiers"])
        self.values = single_token(raw["values"])
        self.categories = {name: single_token(words) for name, words in raw["categories"].items()}

        everything = self.modifiers + self.values + [w for ws in self.categories.values() for w in ws]
        repeated = {w for w in everything if everything.count(w) > 1}
        if repeated:
            # A word in two pools would let a "low" distractor share a token with the target.
            raise ValueError(f"words appear in more than one pool: {sorted(repeated)}")


class Filler:
    """WikiText sentences, tokenized once, that can be sampled while avoiding given token ids."""

    def __init__(self, tokenizer, sentences):
        self.sentences = [encode(tokenizer, " " + s) for s in sentences]
        self.id_sets = [set(ids) for ids in self.sentences]

    def avoiding(self, banned_ids):
        allowed = [ids for ids, id_set in zip(self.sentences, self.id_sets) if not id_set & banned_ids]
        if not allowed:
            raise ValueError("every filler sentence contains a banned token")
        return allowed

    @staticmethod
    def take(allowed, n_tokens, rng):
        """Exactly n_tokens of consecutive allowed sentences from a random start."""
        out, i = [], rng.randrange(len(allowed))
        while len(out) < n_tokens:
            out.extend(allowed[i % len(allowed)])
            i += 1
        # Trim the front, not the back, so whatever follows (a record or the question) comes
        # after a complete sentence.
        return out[len(out) - n_tokens:]


class PromptGenerator:
    PREFIX = "The following text contains codes for several items. A question about one of them comes at the end."
    RECORD = (" The code for", " is", ".")
    # The answer prefix repeats the record wording so the next token is the value token itself,
    # with the same id it has inside the record.
    QUESTION = ("\n\nQuestion: What is the code for", "?\nAnswer: The code for", " is")
    HIGH_CONDITIONS = ("lex", "sem")
    KEY_LEN = 2
    # Calib and eval pair_ids must not collide, since results are joined on pair_id without split.
    PAIR_ID_OFFSET = {"eval": 0, "calib": 1_000_000}

    def __init__(self, model_key, tokenizer, vocab, filler, sink_positions,
                 context_len=1000, lex_share="first", low_partner="random", seed=0, revision=None,
                 sem_share_modifier=False):
        self.model_key = model_key
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.filler = filler
        self.sink_positions = sink_positions
        self.context_len = context_len
        self.lex_share = lex_share
        self.low_partner = low_partner
        self.sem_share_modifier = sem_share_modifier
        self.seed = seed
        self.revision = revision

        self.head = bos_ids(tokenizer) + encode(tokenizer, self.PREFIX)
        self.record_parts = [encode(tokenizer, part) for part in self.RECORD]
        self.question_parts = [encode(tokenizer, part) for part in self.QUESTION]
        self.key_offset = len(self.record_parts[0])
        self.value_offset = self.key_offset + self.KEY_LEN + len(self.record_parts[1])
        self.record_len = self.value_offset + 1 + len(self.record_parts[2])
        self.question_len = sum(len(part) for part in self.question_parts) + 2 * self.KEY_LEN

    def word_id(self, word):
        return encode(self.tokenizer, " " + word)[0]

    def surface_ids(self, words):
        """Single-token ids of each word in its spaced/unspaced, lower/capitalized forms."""
        ids = set()
        for word in words:
            for form in (word, word.capitalize(), " " + word, " " + word.capitalize()):
                encoded = encode(self.tokenizer, form)
                if len(encoded) == 1:
                    ids.add(encoded[0])
        return ids

    def sample_facts(self, n_records, high_condition, target_slot, rng):
        """Keys and values in record order. The low and high keys differ only at distractor slots."""
        n_distractors = n_records - 1
        # The target category must be able to supply every sem distractor; lex pairs use the same
        # rule so the two kinds of pair draw targets from the same categories.
        eligible = sorted(c for c, nouns in self.vocab.categories.items() if len(nouns) >= n_records)
        if not eligible:
            raise ValueError(f"no category has {n_records} single-token nouns; lower N or extend vocab.json")
        category = rng.choice(eligible)
        target_noun = rng.choice(self.vocab.categories[category])
        target_modifier = rng.choice(self.vocab.modifiers)

        matched = self.low_partner == "matched"
        other_categories = [c for c in (eligible if matched else sorted(self.vocab.categories)) if c != category]
        if not other_categories:
            raise ValueError(f"need two categories with {n_records} single-token nouns; lower N or extend vocab.json")
        if matched:
            # One other category for the whole low list, so low and sem lists are equally
            # homogeneous and differ only in whether that category is the target's.
            other_categories = [rng.choice(other_categories)]
        other_nouns = [w for c in other_categories for w in self.vocab.categories[c]]
        other_modifiers = [m for m in self.vocab.modifiers if m != target_modifier]
        # One spare of each: the word the matched low list repeats in place of the target's word.
        *low_nouns, repeated_noun = rng.sample(other_nouns, n_distractors + 1)
        *low_modifiers, repeated_modifier = rng.sample(other_modifiers, n_distractors + 1)
        same_category = [w for w in self.vocab.categories[category] if w != target_noun]
        sem_nouns = rng.sample(same_category, n_distractors)

        if high_condition == "sem":
            # --sem-share-modifier: every distractor (low and sem) takes the target's modifier, so the
            # modifier no longer identifies the target and only the noun's category differs in a pair.
            modifiers = [target_modifier] * n_distractors if self.sem_share_modifier else low_modifiers
            low_keys = list(zip(modifiers, low_nouns))
            high_keys = list(zip(modifiers, sem_nouns))
        else:
            share_first = {"first": [True] * n_distractors, "second": [False] * n_distractors,
                           "mixed": [d % 2 == 0 for d in range(n_distractors)]}[self.lex_share]
            low_keys, high_keys = [], []
            # A lex key and its low partner differ in exactly one word: the target's word in lex,
            # and in low either an unrelated word (random) or one word repeated down the list
            # (matched), which keeps the amount of within-list repetition equal across the pair.
            for first, modifier, noun in zip(share_first, low_modifiers, low_nouns):
                if first:
                    low_keys.append((repeated_modifier if matched else modifier, noun))
                    high_keys.append((target_modifier, noun))
                else:
                    low_keys.append((modifier, repeated_noun if matched else noun))
                    high_keys.append((modifier, target_noun))

        target_key = (target_modifier, target_noun)
        for keys in (low_keys, high_keys):
            keys.insert(target_slot, target_key)
        return {"low": low_keys, high_condition: high_keys, "values": rng.sample(self.vocab.values, n_records)}

    def record_ids(self, key, value):
        pre, mid, end = self.record_parts
        return pre + [self.word_id(w) for w in key] + mid + [self.word_id(value)] + end

    def build_pair(self, pair_id, split, high_condition, n_records, target_slot, facts_rng, filler_rng):
        facts = self.sample_facts(n_records, high_condition, target_slot, facts_rng)
        values = facts["values"]
        target_key = facts["low"][target_slot]

        # Filler must not contain any key or value token of either prompt, otherwise it would add
        # unrecorded copies of the answer or extra lexical matches for the query.
        used_words = {w for cond in ("low", high_condition) for key in facts[cond] for w in key} | set(values)
        allowed = self.filler.avoiding(self.surface_ids(used_words))

        budget = self.context_len - len(self.head) - n_records * self.record_len - self.question_len
        if budget < 0:
            raise ValueError(f"{n_records} records do not fit in {self.context_len} tokens")
        n_gaps = n_records + 1
        gap_sizes = [budget // n_gaps + (g < budget % n_gaps) for g in range(n_gaps)]
        gaps = [self.filler.take(allowed, size, filler_rng) for size in gap_sizes]
        record_fillers = [self.filler.take(allowed, self.record_len, filler_rng) for _ in range(n_records)]

        record_starts, position = [], len(self.head)
        for size in gap_sizes[:-1]:
            position += size
            record_starts.append(position)
            position += self.record_len

        q_pre, q_mid, q_end = self.question_parts
        key_ids = [self.word_id(w) for w in target_key]
        question = q_pre + key_ids + q_mid + key_ids + q_end
        question_start = self.context_len - self.question_len
        question_key_starts = [question_start + len(q_pre),
                               question_start + len(q_pre) + self.KEY_LEN + len(q_mid)]

        value_ids = [self.word_id(v) for v in values]
        rows = []
        for condition in ("low", high_condition, "nodist"):
            present = [target_slot] if condition == "nodist" else list(range(n_records))
            keys = facts["low" if condition == "nodist" else condition]
            slots = [self.record_ids(keys[s], values[s]) if s in present else record_fillers[s]
                     for s in range(n_records)]
            tokens = list(self.head)
            for gap, slot in zip(gaps, slots):
                tokens += gap + slot
            tokens += gaps[-1] + question
            rows.append({
                "pair_id": pair_id,
                "condition": condition,
                "high_condition": high_condition,
                "model": self.model_key,
                "revision": self.revision,
                "split": split,
                "N": len(present),
                "reference_N": n_records,
                "keys": [" ".join(keys[s]) for s in present],
                "values": [values[s] for s in present],
                "text": self.tokenizer.decode(tokens),
                "tokens": tokens,
                "target_value_id": value_ids[target_slot],
                # Kept for nodist too (where these values are absent from the context) so the
                # logit margin is taken over the same candidate set as in the rest of the pair.
                "distractor_value_ids": [v for s, v in enumerate(value_ids) if s != target_slot],
                "key_positions": [[record_starts[s] + self.key_offset + k for k in range(self.KEY_LEN)]
                                  for s in present],
                "value_positions": [record_starts[s] + self.value_offset for s in present],
                "target_slot": present.index(target_slot),
                "reference_target_slot": target_slot,
                "record_spans": [[record_starts[s], record_starts[s] + self.record_len] for s in present],
                "question_start": question_start,
                "question_key_positions": [[start + k for k in range(self.KEY_LEN)] for start in question_key_starts],
                "answer_position": self.context_len - 1,
                "sink_positions": self.sink_positions,
            })
        self.check_pair(rows, value_ids)
        return rows

    def check_pair(self, rows, value_ids):
        low, high, nodist = rows
        for row in rows:
            tokens = row["tokens"]
            assert len(tokens) == self.context_len
            assert tokens[row["value_positions"][row["target_slot"]]] == row["target_value_id"]
            assert row["answer_position"] == len(tokens) - 1
            expected = 1 if row["condition"] == "nodist" else len(value_ids)
            assert sum(tokens.count(v) for v in value_ids) == expected, "a value token leaked outside its record"
        assert [low["tokens"][p] for p in low["value_positions"]] == value_ids
        distractor_key_positions = {p for s, span in enumerate(low["key_positions"])
                                    if s != low["target_slot"] for p in span}
        differing = {p for p, (a, b) in enumerate(zip(low["tokens"], high["tokens"])) if a != b}
        assert differing and differing <= distractor_key_positions, "pair differs outside distractor keys"
        assert low["key_positions"][low["target_slot"]] == nodist["key_positions"][0]

    def generate(self, split, n_records, pairs_per_condition):
        # Facts get their own stream, independent of the tokenizer, so a pair_id names the same
        # records in every model as long as the vocabulary was filtered with the same tokenizers.
        facts_rng = random.Random(f"{self.seed}/{split}/{n_records}/facts")
        filler_rng = random.Random(f"{self.seed}/{split}/{n_records}/filler")
        rows = []
        for c, high_condition in enumerate(self.HIGH_CONDITIONS):
            target_slots = [p % n_records for p in range(pairs_per_condition)]
            facts_rng.shuffle(target_slots)
            for p, target_slot in enumerate(target_slots):
                pair_id = self.PAIR_ID_OFFSET[split] + c * pairs_per_condition + p
                rows += self.build_pair(pair_id, split, high_condition, n_records, target_slot,
                                        facts_rng, filler_rng)
        return rows


def load_tokenizer(model_key):
    from transformers import AutoTokenizer

    hf_name, revision = MODELS[model_key]
    return AutoTokenizer.from_pretrained(hf_name, revision=revision)


def load_sink_positions(model_key):
    path = Path(__file__).resolve().parent.parent / "heads" / "results" / model_key / "sinks.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run heads/find_sinks.py first, or pass --sink-positions")
    return json.loads(path.read_text())["sink_positions"]


def main():
    data_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b", choices=MODELS)
    p.add_argument("--vocab-models", nargs="+", default=list(MODELS), choices=MODELS,
                   help="words must be single-token in all of these; keep it fixed across models")
    p.add_argument("--split", required=True, choices=PromptGenerator.PAIR_ID_OFFSET)
    p.add_argument("--n-records", type=int, nargs="+", required=True, help="one output file per N")
    p.add_argument("--pairs", type=int, default=200, help="pairs per high-similarity condition")
    p.add_argument("--context-len", type=int, default=1000)
    p.add_argument("--lex-share", default="first", choices=["first", "second", "mixed"],
                   help="which word of the target key the lex distractors share")
    p.add_argument("--sem-share-modifier", action="store_true",
                   help="sem pairs: all distractors take the target's modifier (removes the modifier shortcut)")
    p.add_argument("--low-partner", default="random", choices=["random", "matched"],
                   help="random: unrelated low keys (the proposal); matched: low keys repeat like the high keys")
    p.add_argument("--sink-positions", type=int, nargs="+")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tokenizers = {key: load_tokenizer(key) for key in set(args.vocab_models) | {args.model}}
    tokenizer = tokenizers[args.model]
    vocab = Vocabulary(data_dir / "vocab.json", [tokenizers[key] for key in args.vocab_models])
    print(f"vocabulary: {len(vocab.modifiers)} modifiers, {len(vocab.values)} values, nouns per category "
          f"{ {c: len(ws) for c, ws in vocab.categories.items()} }")

    generator = PromptGenerator(
        args.model, tokenizer, vocab, Filler(tokenizer, load_filler_sentences()),
        args.sink_positions or load_sink_positions(args.model),
        context_len=args.context_len, lex_share=args.lex_share, low_partner=args.low_partner,
        sem_share_modifier=args.sem_share_modifier,
        seed=args.seed, revision=MODELS[args.model][1])

    out_dir = data_dir / "prompts" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    for n_records in args.n_records:
        rows = generator.generate(args.split, n_records, args.pairs)
        path = out_dir / f"{args.split}_N{n_records}.jsonl"
        with open(path, "w") as f:
            for row in rows:
                # Which tokenizers filtered the word pools: prompts built from different sets hold
                # different records and must not be mixed or compared across models.
                row["vocab_models"] = sorted(set(args.vocab_models))
                f.write(json.dumps(row) + "\n")
        print(f"wrote {len(rows)} prompts to {path}")


if __name__ == "__main__":
    main()
