"""Diagnostic: is the semantic condition easy because meaning doesn't interfere, or because of the
modifier shortcut? (Calibration split only; does not modify data/generate.py.)

Builds the semantic family two ways from the same facts and seed:
  orig    Anne's design. Distractors keep their own modifiers:  low "green lemon", sem "green heron".
  shared  Every distractor takes the TARGET's modifier:          low "blue lemon",  sem "blue heron".
In both, a pair differs only in the distractor nouns (same vs different category as the target), so
Anne's check_pair still applies. Comparing sem-vs-low in `shared` tests semantic interference with
the modifier shortcut removed.

Usage: python interventions/diag_semantic.py --model qwen2.5-1.5b --n-records 8 --pairs 100 --out <dir>
Writes <dir>/calib_sem_<variant>_N<N>.jsonl (semantic family only: low, sem, nodist rows).
"""
import argparse
import json
from pathlib import Path

import util  # noqa: F401  (sets sys.path)
from common import MODELS, load_filler_sentences
from generate import Filler, PromptGenerator, Vocabulary, load_sink_positions, load_tokenizer


class SharedModifierGenerator(PromptGenerator):
    """Semantic pairs whose distractors all carry the target's modifier."""

    def sample_facts(self, n_records, high_condition, target_slot, rng):
        facts = super().sample_facts(n_records, high_condition, target_slot, rng)
        if high_condition == "sem":
            target_modifier = facts["low"][target_slot][0]
            for cond in ("low", "sem"):
                facts[cond] = [key if s == target_slot else (target_modifier, key[1])
                               for s, key in enumerate(facts[cond])]
        return facts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--n-records", type=int, nargs="+", default=[8])
    p.add_argument("--pairs", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tokenizers = {k: load_tokenizer(k) for k in MODELS}  # vocab filtered with both, as in the real data
    tok = tokenizers[a.model]
    vocab = Vocabulary(util.ROOT / "data/vocab.json", list(tokenizers.values()))
    filler = Filler(tok, load_filler_sentences())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for variant, cls in [("orig", PromptGenerator), ("shared", SharedModifierGenerator)]:
        gen = cls(a.model, tok, vocab, filler, load_sink_positions(a.model), low_partner="matched",
                  lex_share="mixed", seed=a.seed, revision=MODELS[a.model][1])
        for n in a.n_records:
            rows = [r for r in gen.generate("calib", n, a.pairs) if r["high_condition"] == "sem"]
            path = out / f"calib_sem_{variant}_N{n}.jsonl"
            with open(path, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            ex = next(r for r in rows if r["condition"] == "sem")
            exl = next(r for r in rows if r["condition"] == "low" and r["pair_id"] == ex["pair_id"])
            print(f"{variant} N={n}: {len(rows)} rows -> {path}\n  target {ex['keys'][ex['target_slot']]!r}"
                  f"\n  low keys {exl['keys']}\n  sem keys {ex['keys']}")


if __name__ == "__main__":
    main()
