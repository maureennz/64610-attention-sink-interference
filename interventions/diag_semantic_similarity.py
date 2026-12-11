"""Diagnostic: within a prompt, does the model favour distractors whose noun is closer to the target's?

Similarity is cosine similarity of input embeddings (Llama-3.2-1B, and the tested model as a check);
preference is the distractor value's logit at the answer position. Reports, bootstrapped over prompts,
the within-prompt Spearman correlation, the most- minus least-similar logit, and how often intrusions
come from the most-similar distractor. Low-similarity prompts serve as a baseline.

Usage: python interventions/diag_semantic_similarity.py --prompts <a.jsonl> [<b.jsonl> ...] --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import util
from common import MODELS


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def embedding_table(model_key, words):
    """Unit-normalised input-embedding vector for each word (single token with a leading space)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, rev = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    emb = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.float32).get_input_embeddings().weight
    out = {}
    for w in words:
        ids = tok(" " + w, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, (model_key, w, ids)
        v = emb[ids[0]].detach().float()
        out[w] = (v / v.norm()).cpu().numpy()
    return out


def boot(values, b=5000, seed=0):
    v = np.asarray([x for x in values if np.isfinite(x)])
    idx = np.random.default_rng(seed).integers(0, len(v), size=(b, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), len(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--prompts", nargs="+", required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    files = {Path(f).stem: util.load_prompts(f) for f in a.prompts}
    words = {k.split()[1] for rows in files.values() for r in rows for k in r["keys"]}
    sims = {"llama": embedding_table("llama-3.2-1b", words), "qwen": embedding_table(a.model, words)}
    model = util.load_tl(a.model)
    report = {}
    for name, rows in files.items():
        rows = [r for r in rows if r["condition"] in ("low", "sem")]
        logits = []
        for k in range(0, len(rows), a.batch):
            tokens = torch.tensor([r["tokens"] for r in rows[k:k + a.batch]], device=model.cfg.device)
            with torch.inference_mode():
                logits.append(model(tokens)[:, -1].float().cpu())
        logits = torch.cat(logits).numpy()
        for cond in ("low", "sem"):
            for src, table in sims.items():
                rho, gap, hit, n_err, n_d = [], [], [], 0, None
                for r, lg in zip(rows, logits):
                    if r["condition"] != cond:
                        continue
                    t = r["target_slot"]
                    tn = r["keys"][t].split()[1]
                    ds = [s for s in range(len(r["keys"])) if s != t]
                    n_d = len(ds)
                    sim = np.array([float(table[tn] @ table[r["keys"][s].split()[1]]) for s in ds])
                    vids = [r["distractor_value_ids"][i] for i in range(len(ds))]
                    pref = lg[vids]
                    rho.append(spearman(sim, pref))
                    gap.append(float(pref[sim.argmax()] - pref[sim.argmin()]))
                    pred = int(lg.argmax())
                    if pred in vids:
                        n_err += 1
                        hit.append(float(vids.index(pred) == int(sim.argmax())))
                key = f"{name}/{cond}/{src}"
                report[key] = {"spearman": boot(rho), "most_minus_least_similar_logit": boot(gap),
                               "intrusions": n_err, "intrusion_on_most_similar": float(np.mean(hit)) if hit else None,
                               "chance": 1 / n_d if n_d else None}
                r_ = report[key]
                print(f"{key:40s} rho {r_['spearman'][0]:+.3f} [{r_['spearman'][1]:+.3f},{r_['spearman'][2]:+.3f}]  "
                      f"most−least {r_['most_minus_least_similar_logit'][0]:+.3f} "
                      f"[{r_['most_minus_least_similar_logit'][1]:+.3f},{r_['most_minus_least_similar_logit'][2]:+.3f}]  "
                      f"intrusions {n_err}, on most-similar {r_['intrusion_on_most_similar']} (chance {r_['chance']:.2f})",
                      flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "similarity_diag.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
