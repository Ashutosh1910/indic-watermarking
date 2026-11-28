#!/usr/bin/env bash
# Sharanga: generation speed benchmark on 1 GPU (bench_gen.py). Log: ashutosh-bench.<jobid>.out
#
#   sbatch promptset/job/bench_gen.sh
#
#SBATCH -p gpu_h200_8
#SBATCH --qos=qos_gpu_h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --job-name=ashutosh-bench
#SBATCH --output=ashutosh-bench.%j.out
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO"
# shellcheck disable=SC1091
source promptset/job/sharanga.env
# shellcheck disable=SC1091
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
python promptset/job/bench_gen.py "$@"
