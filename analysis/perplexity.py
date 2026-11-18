"""WikiText-2 perplexity under an intervention.

`logits_fn(tokens)` maps a [1, seq] LongTensor to [1, seq, vocab] logits; wrap the δ hook in it,
applied at every query position. That is a stronger intervention than the answer-position one
used in the experiments, so treat the result as an upper bound on general damage.
"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "heads"))


def wikitext_chunks(tokenizer, n_chunks=64, seq_len=1024, seed=0):
    from common import bos_ids, filler_token_chunks, load_filler_sentences

    rng = random.Random(seed)
    sentences = load_filler_sentences()
    bos = bos_ids(tokenizer)
    return [bos + [t for c in filler_token_chunks(tokenizer, sentences, seq_len - len(bos), rng) for t in c]
            for _ in range(n_chunks)]


def perplexity(logits_fn, chunks, device="cpu"):
    import torch

    nll, n = 0.0, 0
    for ids in chunks:
        tokens = torch.tensor([ids], device=device)
        with torch.inference_mode():
            logits = logits_fn(tokens)[0, :-1].float()
        nll += torch.nn.functional.cross_entropy(logits, tokens[0, 1:], reduction="sum").item()
        n += len(ids) - 1
    return math.exp(nll / n)


def ppl_row(model, head_set, control, delta, logits_fn, chunks, device="cpu"):
    """One row of the perplexity table."""
    return {"model": model, "head_set": head_set, "control": control, "delta": delta,
            "ppl": perplexity(logits_fn, chunks, device), "n_tokens": sum(len(c) - 1 for c in chunks)}
