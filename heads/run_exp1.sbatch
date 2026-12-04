#!/bin/bash
# Exp 1 end to end for one model: capture (GPU) -> head selection (calib) -> analysis (eval).
# Submit from the repo root:  sbatch heads/run_exp1.sbatch [qwen2.5-1.5b] [N] [heads_file]
# heads_file (optional): fixed retrieval set, e.g. interventions/head_sets/qwen2.5-1.5b_final.json
#SBATCH -J exp1
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out

set -euo pipefail
MODEL=${1:-qwen2.5-1.5b}
N=${2:-8}
HEADS_FILE=${3:-}

module load miniforge/25.11.0-0
eval "$(conda shell.bash hook)"
conda activate attn-sink

nvidia-smi --query-gpu=name,memory.total --format=csv
python -u heads/exp1_capture.py --model "$MODEL" --split calib eval --n-records "$N"
if [ -n "$HEADS_FILE" ]; then
  python heads/select_heads.py --model "$MODEL" --heads-file "$HEADS_FILE"
else
  SC=heads/results/$MODEL/head_scores/scores_low_nodist.json
  python heads/select_heads.py --model "$MODEL" $( [ -f "$SC" ] && echo --from-scores "$SC" )
fi
python heads/exp1_analyze.py --model "$MODEL"
