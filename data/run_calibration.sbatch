#!/bin/bash
# Generate the calib prompts for a grid of N and measure unmodified accuracy on each.
# Submit from the repo root:  sbatch data/run_calibration.sbatch [qwen2.5-1.5b|llama-3.2-1b]
#SBATCH -J calib
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out

set -euo pipefail
MODEL=${1:-qwen2.5-1.5b}
GRID="4 8 12 16 24 32"

module load miniforge/25.11.0-0
eval "$(conda shell.bash hook)"
conda activate attn-sink

python data/generate.py --model "$MODEL" --split calib --pairs 100 --n-records $GRID
python data/calibrate.py --model "$MODEL" --n-records $GRID
