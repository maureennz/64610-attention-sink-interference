#!/bin/bash
# Retrieval-head scores on calibration prompts (select_heads.py). Submit from the repo root; arguments go to select_heads.py:
#   sbatch interventions/run_select_heads.sbatch --model qwen2.5-1.5b --prompts ... --out <file>
#SBATCH -J iv-heads
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out

set -euo pipefail
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}

module load miniforge/25.11.0-0
eval "$(conda shell.bash hook)"
conda activate attn-sink

nvidia-smi --query-gpu=name,memory.total --format=csv
cd interventions
python select_heads.py "$@"
