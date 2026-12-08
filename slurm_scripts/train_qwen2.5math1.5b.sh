#!/usr/bin/env bash
set -euo pipefail

: "${TASK:?TASK must be set by a benchmark launcher}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

DATA_DIR="${DATA_DIR:-${REPO_DIR}/data}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Math-1.5B}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_DIR}/outputs}"
CONDA_ENV="${CONDA_ENV:-verl}"

if [[ -n "${CONDA_ENV}" ]] && command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV}"
fi

for split in train test; do
    data_file="${DATA_DIR}/${TASK}/${split}.parquet"
    if [[ ! -f "${data_file}" ]]; then
        echo "Missing dataset file: ${data_file}" >&2
        exit 2
    fi
done

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export PYTHONUNBUFFERED=1
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
unset ROCR_VISIBLE_DEVICES
unset VLLM_ATTENTION_BACKEND

if [[ -n "${SLURM_JOB_NODELIST:-}" ]]; then
    export MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)}"
fi
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"

BACKBONE="Qwen2.5-Math-1.5B"
ADVANTAGE="grpo"
K="${K:-3}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1024}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-$((1024 * K))}"
if (( K > 8 )); then
    N="${N:-4}"
else
    N="${N:-16}"
fi

EPISODE="${EPISODE:-20}"
DATA_TRAIN_BATCH_SIZE="${DATA_TRAIN_BATCH_SIZE:-32}"
N_VOTES_PER_PROMPT="${N_VOTES_PER_PROMPT:-32}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-16}"
MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-1}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"

ADAPTIVE_HINT_ENABLE="${ADAPTIVE_HINT_ENABLE:-True}"
ENABLE_LOW="${ENABLE_LOW:-True}"
ENABLE_HIGH="${ENABLE_HIGH:-True}"
LOW_THRESHOLD="${LOW_THRESHOLD:-0.25}"
HIGH_THRESHOLD="${HIGH_THRESHOLD:-0.75}"
ALPHA="${ALPHA:-4.0}"
HIGH_ALPHA="${HIGH_ALPHA:-0.25}"
HINT_BLOCK_SIZE="${HINT_BLOCK_SIZE:-128}"
LOW_NUM_BLOCKS="${LOW_NUM_BLOCKS:-4}"
HIGH_NUM_BLOCKS="${HIGH_NUM_BLOCKS:-2}"
NUM_HINTS_HIGH="${NUM_HINTS_HIGH:-4}"
HINT_NUM_SAMPLES="${HINT_NUM_SAMPLES:-10}"
PHASE1_N_SAMPLES="${PHASE1_N_SAMPLES:-${N_SAMPLES_PER_PROMPT}}"
PHASE2_N_LOW="${PHASE2_N_LOW:-${N_SAMPLES_PER_PROMPT}}"
PHASE2_N_PER_HINT_HIGH="${PHASE2_N_PER_HINT_HIGH:-$((PHASE2_N_LOW / NUM_HINTS_HIGH))}"
N_TOTAL="${N_TOTAL:-$((PHASE1_N_SAMPLES + PHASE2_N_LOW))}"

DATE="$(date +%m%d)"
TIME_TAG="$(date +%H%M%S)"
MODEL="${TASK}-${BACKBONE}"
EXPERIMENT="TTRL-Len@${K}k"
PROJECT_NAME="${PROJECT_NAME:-Hi-TTRL}"
RUN_NAME="${DATE}-${EXPERIMENT}-${MODEL}-${ADVANTAGE}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${MODEL}/${DATE}/${EXPERIMENT}-${ADVANTAGE}-${TIME_TAG}}"

cd "${REPO_DIR}"

python -m verl.trainer.main_ppo \
  --config-name=ppo_trainer_ttrl.yaml \
  "data.train_files=[\"${DATA_DIR}/${TASK}/train.parquet\"]" \
  "data.val_files=[\"${DATA_DIR}/${TASK}/test.parquet\"]" \
  data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
  data.max_response_length="${MAX_RESPONSE_LENGTH}" \
  data.train_batch_size="${DATA_TRAIN_BATCH_SIZE}" \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BATCH_SIZE}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH_SIZE}" \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.03 \
  actor_rollout_ref.actor.optim.warmup_style=cosine \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH_SIZE}" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${MICRO_BATCH_SIZE}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-0.6}" \
  actor_rollout_ref.rollout.n="${N_SAMPLES_PER_PROMPT}" \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.rollout.val_kwargs.n="${N}" \
  actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
  actor_rollout_ref.rollout.max_model_len="$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))" \
  actor_rollout_ref.rollout.max_num_batched_tokens="$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))" \
  actor_rollout_ref.rollout.use_mh_logprobs="${USE_MH_LOGPROBS:-True}" \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  critic.optim.lr=9e-6 \
  critic.model.use_remove_padding=True \
  critic.model.path="${MODEL_PATH}" \
  critic.model.enable_gradient_checkpointing=True \
  critic.ppo_micro_batch_size_per_gpu="${MICRO_BATCH_SIZE}" \
  critic.model.fsdp_config.param_offload=False \
  critic.model.fsdp_config.optimizer_offload=False \
  algorithm.kl_ctrl.kl_coef=0.00 \
  algorithm.adv_estimator="${ADVANTAGE}" \
  custom_reward_function.path="${REPO_DIR}/verl/utils/reward_score/ttrl_math/__init__.py" \
  custom_reward_function.name=reward_func \
  ttrl.enable=True \
  ttrl.n_votes_per_prompt="${N_VOTES_PER_PROMPT}" \
  ttrl.n_samples_per_prompt="${N_SAMPLES_PER_PROMPT}" \
  ttrl.adaptive_hint.enable="${ADAPTIVE_HINT_ENABLE}" \
  ttrl.adaptive_hint.enable_low="${ENABLE_LOW}" \
  ttrl.adaptive_hint.enable_high="${ENABLE_HIGH}" \
  ttrl.adaptive_hint.phase1_n_samples="${PHASE1_N_SAMPLES}" \
  ttrl.adaptive_hint.low_threshold="${LOW_THRESHOLD}" \
  ttrl.adaptive_hint.high_threshold="${HIGH_THRESHOLD}" \
  ttrl.adaptive_hint.alpha="${ALPHA}" \
  ttrl.adaptive_hint.high_alpha="${HIGH_ALPHA}" \
  ttrl.adaptive_hint.hint_block_size="${HINT_BLOCK_SIZE}" \
  ttrl.adaptive_hint.low_num_blocks="${LOW_NUM_BLOCKS}" \
  ttrl.adaptive_hint.high_num_blocks="${HIGH_NUM_BLOCKS}" \
  ttrl.adaptive_hint.num_hints_high="${NUM_HINTS_HIGH}" \
  ttrl.adaptive_hint.hint_num_samples="${HINT_NUM_SAMPLES}" \
  ttrl.adaptive_hint.phase2_n_low="${PHASE2_N_LOW}" \
  ttrl.adaptive_hint.phase2_n_per_hint_high="${PHASE2_N_PER_HINT_HIGH}" \
  ttrl.adaptive_hint.n_total="${N_TOTAL}" \
  "trainer.logger=[console]" \
  trainer.project_name="${PROJECT_NAME}" \
  trainer.experiment_name="${RUN_NAME}" \
  trainer.n_gpus_per_node="${N_GPUS_PER_NODE:-8}" \
  trainer.nnodes="${N_NODES:-1}" \
  trainer.save_freq="${SAVE_FREQ:-200000}" \
  trainer.test_freq="${TEST_FREQ:-2}" \
  trainer.max_actor_ckpt_to_keep=0 \
  trainer.max_critic_ckpt_to_keep=0 \
  trainer.save_best_checkpoint=True \
  "trainer.best_checkpoint_metric=val-core/${TASK}/acc/mean@${N}" \
  trainer.best_checkpoint_mode=max \
  trainer.default_local_dir="${OUTPUT_DIR}" \
  trainer.total_epochs="${EPISODE}" \
  "$@"

echo "Output directory: ${OUTPUT_DIR}"
