#!/bin/bash
# Exp 2 on the sink-rising and sink-falling retrieval heads separately (lex + sem, δ ∈ {−∞, −2, +2}).
# Submit from the repo root:  sbatch interventions/run_headgroups.sbatch
# To use a specific Python:   sbatch --export=ALL,PY=$(which python) interventions/run_headgroups.sbatch
#SBATCH -J iv-headgroups
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=node3006,node3511,node4200
#SBATCH -o slurm-%x-%j.out

set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}
export HF_TOKEN=${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null || true)}
module load miniforge/25.11.0-0
eval "$(conda shell.bash hook)"
conda activate attn-sink
nvidia-smi --query-gpu=name,memory.total --format=csv
PY=${PY:-python}
$PY -c "import sys, torch; print(sys.executable, torch.__version__, torch.cuda.is_available())"

ROOT=$(pwd)
for model in qwen2.5-1.5b llama-3.2-1b; do
  prompts=$ROOT/data/prompts/$model/eval_N8.jsonl
  $PY data/generate.py --model $model --split eval --pairs 200 --n-records 8 \
      --lex-share mixed --low-partner matched --sem-share-modifier
  for group in sink_rising sink_falling; do
    out=$ROOT/interventions/results/headgroups_${model}_${group}
    (cd interventions && $PY run.py --model $model --prompts $prompts \
        --heads $ROOT/interventions/head_sets/${model}_${group}.json \
        --parts main output_scale --deltas neginf -2 2 --out $out)
    for fam in lex sem; do
      $PY interventions/analyze_pilot.py $out --family $fam --b 10000 > $out/summary_$fam.txt
    done
  done
done
