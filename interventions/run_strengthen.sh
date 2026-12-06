#!/bin/bash
# Run from the repo root on Engaging (~/orcd/pool/64610-attention-sink-interference).
# #2 positive control (distractor δ), #3 fresh 300-pair replication (seed 1), #4 N = 16.
set -euo pipefail
module load miniforge/25.11.0-0; eval "$(conda shell.bash hook)"; conda activate attn-sink
REPO=$PWD; P=~/orcd/pool/calib_runs/FINAL_N8/data/prompts; S=~/orcd/pool/calib_runs/STRENGTHEN
FLAGS="--low-partner matched --lex-share mixed --sem-share-modifier --context-len 1000"
for V in s1 n16; do mkdir -p $S/$V; rsync -a --exclude prompts data/ $S/$V/data/; rsync -a --exclude "*.parquet" heads/ $S/$V/heads/; done
for M in qwen2.5-1.5b llama-3.2-1b; do
  python $S/s1/data/generate.py --model $M --split eval --n-records 8 --pairs 300 --seed 1 $FLAGS
  python - "$S/s1/data/prompts/$M/eval_N8.jsonl" <<'PY'
import json, sys
p = sys.argv[1]; rows = [json.loads(l) for l in open(p)]
assert max(r["pair_id"] for r in rows) < 500_000
with open(p, "w") as f:
    for r in rows: r["pair_id"] += 500_000; f.write(json.dumps(r) + "\n")
print("offset", len(rows), "rows")
PY
  python $S/n16/data/generate.py --model $M --split eval --n-records 16 --pairs 200 --seed 0 $FLAGS
done
EX="--exclude=node3006,node3511,node4200"; R=$REPO/interventions/results; H=interventions/head_sets
for M in qwen2.5-1.5b llama-3.2-1b; do
  sbatch $EX -J iv-pos-$M interventions/run_exp.sbatch --model $M --prompts $P/$M/eval_N8.jsonl \
    --heads $H/${M}_final.json --parts distractor --out $R/final_exp2_${M}_distractor
  sbatch $EX -J iv-s1-$M interventions/run_exp.sbatch --model $M --prompts $S/s1/data/prompts/$M/eval_N8.jsonl \
    --heads $H/${M}_final.json --parts main distractor output_scale --out $R/final_exp2_${M}_seed1
  sbatch $EX -J iv-n16-$M interventions/run_exp.sbatch --model $M --prompts $S/n16/data/prompts/$M/eval_N16.jsonl \
    --heads $H/${M}_final.json --parts main distractor --out $R/final_exp2_${M}_n16
done
squeue -u $USER
