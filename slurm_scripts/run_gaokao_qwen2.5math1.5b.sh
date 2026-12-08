#!/usr/bin/env bash
#SBATCH --job-name=hi_ttrl_gaokao_qwen2_5_math_1_5b
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export TASK="${TASK:-GAOKAO-TTT}"
export EPISODE="${EPISODE:-20}"
export DATA_TRAIN_BATCH_SIZE="${DATA_TRAIN_BATCH_SIZE:-32}"
export ADAPTIVE_HINT_ENABLE="${ADAPTIVE_HINT_ENABLE:-True}"
export ENABLE_LOW="${ENABLE_LOW:-True}"
export ENABLE_HIGH="${ENABLE_HIGH:-True}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
export USE_MH_LOGPROBS="${USE_MH_LOGPROBS:-True}"
export N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-4}"

exec "${SCRIPT_DIR}/train_qwen2.5math1.5b.sh" "$@"
