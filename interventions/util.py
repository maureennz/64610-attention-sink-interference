"""Shared helpers: repo paths, model loading, prompts, head lists."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("heads", "data", "analysis"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)


def load_tl(model_key, dtype="float32", device=None):
    import torch
    from common import load_model

    return load_model(model_key, device=device, dtype=getattr(torch, dtype))


def load_prompts(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def dev_prompts(model_key, n_records=16, pairs=4, split="calib", seed=0, context_len=1000, sink_positions=None):
    """Small prompt set for development, built with Anne's generator (vocabulary filtered with this
    model's tokenizer only, so it does not need access to the gated Llama repo)."""
    from common import MODELS, load_filler_sentences
    from generate import Filler, PromptGenerator, Vocabulary, load_sink_positions, load_tokenizer

    tok = load_tokenizer(model_key)
    gen = PromptGenerator(model_key, tok, Vocabulary(ROOT / "data/vocab.json", [tok]),
                          Filler(tok, load_filler_sentences()), sink_positions or load_sink_positions(model_key),
                          context_len=context_len, seed=seed, revision=MODELS[model_key][1])
    return gen.generate(split, n_records, pairs), tok


def load_heads(path_or_key, top=None):
    """Head list [(layer, head)] from a JSON file.

    Accepts heads/results/<model>/retrieval_scores.json (uses `retrieval_heads`, or `top_50`[:top]
    if top is given), a head-set file with a `heads` list (interventions/head_sets/<model>_final.json),
    or a plain JSON list of [layer, head] / {"layer", "head"}.
    """
    path = Path(path_or_key)
    if not path.exists() and (ROOT / path).exists():  # relative to the repo root (jobs run from interventions/)
        path = ROOT / path
    if not path.exists():
        path = ROOT / "heads" / "results" / str(path_or_key) / "retrieval_scores.json"
    obj = json.loads(path.read_text())
    if isinstance(obj, dict) and "heads" in obj:
        items = obj["heads"]
    elif isinstance(obj, dict):
        items = obj["top_50"][:top] if top else obj["retrieval_heads"]
    else:
        items = obj
    out = [(h["layer"], h["head"]) if isinstance(h, dict) else (int(h[0]), int(h[1])) for h in items]
    return out[:top] if top else out


def git_commit():
    import subprocess

    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()
