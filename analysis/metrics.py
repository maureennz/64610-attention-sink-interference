"""Per-prompt metrics from one forward pass, in results-schema column names.

Callers pass the answer-position logits and, for attention metrics, the pre-softmax attention
scores (after the 1/sqrt(d) scaling and any δ) of the selected heads at the answer position.
"""
import string

import numpy as np

PUNCT = set(string.punctuation) | {"…", "–", "—", "“", "”", "‘", "’"}


def _np(x):
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def output_metrics(logits, target_id, distractor_ids):
    """logits: [vocab] at the answer position."""
    logits = _np(logits)
    target = logits[target_id]
    distractors = logits[list(distractor_ids)]
    pred = int(logits.argmax())
    return {
        "logit_target": float(target),
        "logit_best_distractor": float(distractors.max()),
        "logit_margin": float(target - distractors.max()),
        # log p/(1-p) for the target under a softmax restricted to the record values
        "logodds_target": float(target - np.logaddexp.reduce(distractors)),
        "pred_value_id": pred,
        "correct": pred == target_id,
        "intrusion": pred in set(distractor_ids),
    }


def punct_positions(tokens, tokenizer):
    """Positions whose token is only punctuation and/or whitespace (e.g. '.', ',', '\\n\\n')."""
    out = []
    for i, t in enumerate(tokens):
        s = tokenizer.decode([t])
        if s and all(c in PUNCT or c.isspace() for c in s):
            out.append(i)
    return out


def prefix_len(tokenizer):
    """Length of BOS + the fixed prompt prefix from data/generate.py."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
    from generate import PromptGenerator, bos_ids, encode

    return len(bos_ids(tokenizer) + encode(tokenizer, PromptGenerator.PREFIX))


def region_masks(prompt, punct, prefix_len):
    """Disjoint boolean masks over positions that together cover the whole prompt.

    prompt: a row of data/prompts/*.jsonl; punct: punct_positions(prompt["tokens"], tok).
    sink, target value, distractor values, punctuation, filler, other (prefix, rest of the
    records, question).
    """
    S = len(prompt["tokens"])
    t = prompt["target_slot"]
    values = prompt["value_positions"]

    def mask(positions):
        m = np.zeros(S, bool)
        m[list(positions)] = True
        return m

    sink = mask(prompt["sink_positions"])
    target = mask([values[t]])
    distractors = mask(v for i, v in enumerate(values) if i != t)
    punct = mask(punct) & ~(sink | target | distractors)

    filler = mask(range(prefix_len, prompt["question_start"]))
    for start, end in prompt["record_spans"]:
        filler[start:end] = False
    filler &= ~(sink | punct)

    other = ~(sink | target | distractors | punct | filler)
    return {"sink": sink, "target": target, "distractors": distractors, "punct": punct,
            "filler": filler, "other": other}


def attention_metrics(scores, prompt, masks):
    """scores: [heads, seq] pre-softmax scores at the answer position for the selected heads.

    Returns (head_averaged dict, list of per-head dicts). nodist prompts get qk_margin = NaN.
    """
    s = _np(scores)
    if s.ndim == 1:
        s = s[None]
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)

    sink = masks["sink"]
    t = prompt["target_slot"]
    values = prompt["value_positions"]
    others = [v for i, v in enumerate(values) if i != t]
    per_head = {
        "sink_mass": p[:, sink].sum(-1),
        # several sink positions act as one merged key: logsumexp of their scores
        "sink_score": np.logaddexp.reduce(s[:, sink], axis=-1),
        # logit of sink_mass; unlike sink_score, unchanged when every score at the query shifts equally
        "sink_rel": np.logaddexp.reduce(s[:, sink], axis=-1) - np.logaddexp.reduce(s[:, ~sink], axis=-1),
        "qk_margin": (s[:, values[t]] - s[:, others].max(-1)) if others else np.full(len(s), np.nan),
        "attn_target": p[:, masks["target"]].sum(-1),
        "attn_distractors": p[:, masks["distractors"]].sum(-1),
        "attn_punct": p[:, masks["punct"]].sum(-1),
        "attn_filler": p[:, masks["filler"]].sum(-1),
        "attn_other": p[:, masks["other"]].sum(-1),
    }
    averaged = {k: float(v.mean()) for k, v in per_head.items()}
    heads = [{k: float(v[h]) for k, v in per_head.items()} for h in range(len(s))]
    return averaged, heads
