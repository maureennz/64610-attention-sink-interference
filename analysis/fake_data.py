"""Fake results/head_stats/ppl tables in the results schema, with a planted interaction.

Retrieval heads, control none: weakening the sink (δ < 0) raises the margin by
SLOPE[cond] * -δ, so the planted Δ_interaction at δ is (0.45 - 0.15) * -δ.

Usage: python analysis/fake_data.py --out analysis/fake
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DELTAS = [-np.inf, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0]
SLOPE = {"low": 0.15, "high": 0.45, "nodist": 0.05}
BASE_MARGIN = {"low": 6.0, "high": 3.5, "nodist": 7.0}
INF_AS = -6.0
PATCH_SHARE = 0.4  # fraction of the low − high margin gap closed by patching


def planted_interaction(delta):
    d = INF_AS if np.isneginf(delta) else delta
    return (SLOPE["high"] - SLOPE["low"]) * -d


def make(pairs=100, n_records=16, n_random=3, n_heads=12, seed=0):
    rng = np.random.default_rng(seed)
    configs = [("retrieval", "none", 0)] + [(f"random_{k}", "none", 0) for k in range(n_random)] + \
              [("retrieval", "nonsink", 500), ("retrieval", "output_scale", 0)]
    stamp = datetime.now(timezone.utc).isoformat()
    rows, heads = [], []
    for f, family in enumerate(["lex", "sem"]):
        for p in range(pairs):
            pair_id = f * pairs + p
            slot = p % n_records
            pair_effect = rng.normal(0, 1)
            for cond in ["low", family, "nodist"]:
                kind = "high" if cond == family else cond
                m0 = BASE_MARGIN[kind] + pair_effect + rng.normal(0, 1.5)
                sink0 = 6.0 + 0.5 * (kind == "high") + rng.normal(0, 0.5)
                ident = {"model": "qwen2.5-1.5b", "pair_id": pair_id, "condition": cond,
                         "high_condition": family, "split": "eval",
                         "target_slot": 0 if cond == "nodist" else slot,
                         "N": 1 if cond == "nodist" else n_records}
                for head_set, control, pos in configs:
                    active = head_set == "retrieval" and control == "none"
                    for delta in DELTAS:
                        d = INF_AS if np.isneginf(delta) else delta
                        slope = SLOPE[kind] if active else 0.03
                        margin = m0 - slope * d + (rng.normal(0, 0.4) if delta != 0 else 0)
                        target = 20 + rng.normal(0, 1)
                        correct = margin > 0 and rng.random() > 0.02
                        rows.append({**ident, "experiment": "exp2", "head_set": head_set, "control": control,
                                     "intervened_pos": pos, "delta": delta,
                                     "logit_target": target, "logit_best_distractor": target - margin,
                                     "logit_margin": margin, "logodds_target": margin - np.log(n_records - 1),
                                     "pred_value_id": 1 if correct else 2, "correct": bool(correct),
                                     "intrusion": bool(not correct and margin < 0),
                                     "sink_mass": float(1 / (1 + np.exp(-(sink0 + d - 8)))),
                                     "sink_score": sink0 + (d if active else 0),
                                     "sink_rel": sink0 + d - 8,
                                     "qk_margin": np.nan if cond == "nodist" else margin / 3 + rng.normal(0, 0.3),
                                     "attn_target": 0.17, "attn_distractors": 0.1, "attn_punct": 0.03,
                                     "attn_filler": 0.2, "attn_other": 0.35,
                                     "git_commit": "fake", "timestamp": stamp})
                for h in range(n_heads):
                    # half the heads raise their sink score under interference, a few lower it
                    rise = 0.8 if h < n_heads // 2 else (-0.4 if h >= n_heads - 2 else 0.0)
                    heads.append({**ident, "experiment": "exp1", "head_set": "retrieval", "control": "none",
                                  "intervened_pos": 0, "delta": 0.0, "layer": 14 + h // 4, "head": h % 4,
                                  "sink_score": (sc := 6 + rise * (kind == "high") + rng.normal(0, 0.6)),
                                  "sink_rel": sc - 8,
                                  "sink_mass": 0.15, "qk_margin": np.nan if cond == "nodist" else 1.0,
                                  "attn_target": 0.17, "git_commit": "fake", "timestamp": stamp})
    results = pd.DataFrame(rows)
    base = results[(results.delta == 0) & (results.head_set == "retrieval") & (results.control == "none")]
    low = base[base.condition == "low"].set_index("pair_id").logit_margin
    patch = base[base.condition == base.high_condition].copy()
    gap = low.loc[patch.pair_id].to_numpy() - patch.logit_margin.to_numpy()
    patch["logit_margin"] += PATCH_SHARE * gap + rng.normal(0, 0.3, len(patch))
    patch["experiment"], patch["delta"] = "patch", np.nan
    results = pd.concat([results, patch], ignore_index=True)

    ppl = [{"model": "qwen2.5-1.5b", "head_set": hs, "control": c, "delta": delta,
            "ppl": 9.5 * np.exp(0.002 * (INF_AS if np.isneginf(delta) else delta) ** 2 * (hs == "retrieval" and c == "none")),
            "n_tokens": 64 * 1023}
           for hs, c, _ in configs for delta in DELTAS]
    return results, pd.DataFrame(heads), pd.DataFrame(ppl)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "fake"))
    p.add_argument("--pairs", type=int, default=100)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in zip(["results", "head_stats", "ppl"], make(args.pairs)):
        df.to_parquet(out / f"{name}.parquet", index=False)
        print(f"wrote {len(df)} rows to {out / name}.parquet")


if __name__ == "__main__":
    main()
