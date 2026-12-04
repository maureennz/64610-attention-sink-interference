#!/bin/bash
# Runs Anne's data/generate.py + data/calibrate.py (unmodified) for one prompt setting, in its own copy
# of the repo so settings don't overwrite each other's calibration/ outputs.
#   sbatch interventions/run_calibration_grid.sbatch <copy_dir> "<N list>" [extra generate.py flags...]
#SBATCH -J calib-grid
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o slurm-%x-%j.out

set -euo pipefail
DIR=$1; GRID=$2; shift 2
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}
export HF_TOKEN=${HF_TOKEN:-$(cat ~/.cache/huggingface/token)}

module load miniforge/25.11.0-0
eval "$(conda shell.bash hook)"
conda activate attn-sink

cd "$DIR"
echo "setting: $* ; N: $GRID"
python data/generate.py --model qwen2.5-1.5b --split calib --pairs 100 --n-records $GRID "$@"
python data/calibrate.py --model qwen2.5-1.5b --n-records $GRID
