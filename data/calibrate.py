"""Choose N (records per prompt) from unmodified accuracy on the calib prompts.

For each N this runs the unmodified model and writes one prediction row per prompt (results-schema
column names, delta = 0) plus a summary. An N is eligible for a similarity family (lex or sem) if
that family's accuracy is 60-85% and at least --min-gap below its own low partners, so the
difficulty comes from similarity and not just from the number of records.

Usage (from the repo root, after generate.py --split calib):
  python data/calibrate.py --model qwen2.5-1.5b --n-records 4 8 12 16 24 32
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "heads"))
from common import MODELS, save_json  # noqa: E402


class Calibrator:
    BAND = (0.60, 0.85)
    FAMILIES = ("lex", "sem")
    ID_COLUMNS = ("model", "pair_id", "condition", "high_condition", "split", "target_slot", "N", "reference_N")

    @staticmethod
    def load_model(model_key):
        """Plain Hugging Face model: baseline logits need no attention hooks, so this does not
        depend on the TransformerLens pipeline in heads/."""
        import torch
        from transformers import AutoModelForCausalLM

        hf_name, revision = MODELS[model_key]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # float32 like heads/common.load_model, so these numbers match the delta=0 runs downstream.
        return AutoModelForCausalLM.from_pretrained(hf_name, revision=revision, dtype=torch.float32).to(device).eval()

    @staticmethod
    def answer_logits(model, rows, batch_size):
        """[n_prompts, vocab] next-token logits at the answer position."""
        import torch

        out = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            # logits_to_keep=1 only returns the last position, which is where every prompt ends.
            assert all(r["answer_position"] == len(r["tokens"]) - 1 for r in batch)
            tokens = torch.tensor([r["tokens"] for r in batch], device=model.device)
            with torch.inference_mode():
                logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1]
            out.append(logits.float().cpu().numpy())
        return np.concatenate(out)

    @classmethod
    def predictions(cls, rows, logits):
        """One row per prompt with the results-schema output metrics."""
        out = []
        for row, row_logits in zip(rows, logits):
            predicted = int(row_logits.argmax())
            target_logit = float(row_logits[row["target_value_id"]])
            distractor_logits = row_logits[row["distractor_value_ids"]].astype(np.float64)
            out.append({
                **{column: row[column] for column in cls.ID_COLUMNS},
                "control": "none",
                "delta": 0,
                "logit_target": target_logit,
                "logit_best_distractor": float(distractor_logits.max()),
                "logit_margin": target_logit - float(distractor_logits.max()),
                "logodds_target": target_logit - float(np.logaddexp.reduce(distractor_logits)),
                "pred_value_id": predicted,
                "correct": predicted == row["target_value_id"],
                "intrusion": predicted in row["distractor_value_ids"],
            })
        return out

    @staticmethod
    def summarize(predictions):
        """{family: {condition: metrics}}; low and nodist are split by the family they are paired with."""
        groups = defaultdict(list)
        for prediction in predictions:
            groups[prediction["high_condition"], prediction["condition"]].append(prediction)
        table = defaultdict(dict)
        for (family, condition), group in sorted(groups.items()):
            table[family][condition] = {
                "n": len(group),
                "accuracy": round(float(np.mean([g["correct"] for g in group])), 4),
                # Accuracy among the record values only: separates "picked a distractor" from
                # "started the answer with some other token".
                "candidate_accuracy": round(float(np.mean([g["logit_margin"] > 0 for g in group])), 4),
                "intrusion_rate": round(float(np.mean([g["intrusion"] for g in group])), 4),
                "logit_margin": round(float(np.mean([g["logit_margin"] for g in group])), 4),
            }
        return dict(table)

    @classmethod
    def recommend(cls, per_n, min_gap):
        """Eligible N closest to the middle of the band, per family and for both at once (None if none)."""
        low_edge, high_edge = cls.BAND

        def eligible(n_records, family):
            high = per_n[n_records][family][family]["accuracy"]
            low = per_n[n_records][family]["low"]["accuracy"]
            return low_edge <= high <= high_edge and low - high >= min_gap - 1e-9

        def off_centre(n_records, families):
            return float(np.mean([abs(per_n[n_records][f][f]["accuracy"] - (low_edge + high_edge) / 2)
                                  for f in families]))

        def best(families):
            candidates = [n for n in per_n if all(eligible(n, f) for f in families)]
            return min(candidates, key=lambda n: off_centre(n, families)) if candidates else None

        return {"common": best(cls.FAMILIES), **{family: best([family]) for family in cls.FAMILIES}}


def main():
    data_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-1.5b", choices=MODELS)
    p.add_argument("--n-records", type=int, nargs="+", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--min-gap", type=float, default=0.10, help="required accuracy drop from low to lex/sem")
    args = p.parse_args()

    model = Calibrator.load_model(args.model)
    out_dir = data_dir / "calibration" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    per_n = {}
    for n_records in args.n_records:
        prompts_path = data_dir / "prompts" / args.model / f"calib_N{n_records}.jsonl"
        rows = [json.loads(line) for line in open(prompts_path)]
        predictions = Calibrator.predictions(rows, Calibrator.answer_logits(model, rows, args.batch_size))
        with open(out_dir / f"predictions_N{n_records}.jsonl", "w") as f:
            f.writelines(json.dumps(prediction) + "\n" for prediction in predictions)
        per_n[n_records] = Calibrator.summarize(predictions)
        print(f"N={n_records}: " + "; ".join(
            f"{family}-pairs " + " ".join(f"{c} {m['accuracy']:.2f}" for c, m in conditions.items())
            for family, conditions in per_n[n_records].items()), flush=True)

    recommended = Calibrator.recommend(per_n, args.min_gap)
    print(f"recommended N: {recommended}")
    save_json({"model": args.model, "revision": MODELS[args.model][1], "band": Calibrator.BAND,
               "min_gap": args.min_gap, "recommended_N": recommended, "per_N": per_n}, out_dir / "summary.json")


if __name__ == "__main__":
    main()
