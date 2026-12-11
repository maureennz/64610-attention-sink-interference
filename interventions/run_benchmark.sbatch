#!/bin/bash
# Inference benchmark (benchmark.py). Submit from the repo root:
#   sbatch interventions/run_benchmark.sbatch [qwen2.5-1.5b|llama-3.2-1b]
#SBATCH -J iv-bench
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out

set -euo pipefail
MODEL=${1:-qwen2.5-1.5b}
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}

module load miniforge/25.11.0-0
eval "$(conda shell.bash hook)"
conda activate attn-sink

nvidia-smi --query-gpu=name,memory.total --format=csv
cd interventions
python benchmark.py --model "$MODEL" "${@:2}"
