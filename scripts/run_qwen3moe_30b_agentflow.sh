#!/usr/bin/env bash
# GRPO training for Qwen3-30B-A3B (MoE) on AgentFlow data
# Stack: FSDP2 + LoRA (training) + sglang (rollout)
#
# Based on:
#   - verl/examples/grpo_trainer/run_qwen3-4b_gsm8k_grpo_lora_merge.sh  (FSDP2 + LoRA)
#   - verl/examples/grpo_trainer/run_gptoss_20b.sh                      (sglang rollout)
#
# Hardware: 8x H20 96GB (or 8x A100 80GB)
# Usage:
#   bash scripts/run_qwen3moe_30b_agentflow.sh
#   NNODES=2 bash scripts/run_qwen3moe_30b_agentflow.sh  # multi-node

set -x

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

TIMESTAMP=$(date +%Y%m%d.%H%M%S)

# --- Paths ---
TRAIN_FILE="${TRAIN_FILE:-${PROJECT_DIR}/data/train.parquet}"
VAL_FILE="${VAL_FILE:-${PROJECT_DIR}/data/val.parquet}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-30B-A3B}"
REWARD_FN_PATH="${PROJECT_DIR}/reward_fn.py"

# --- Hardware ---
NGPUS=${NGPUS:-8}
NNODES=${NNODES:-1}

# --- Output ---
project_name='agentflow_grpo'
experiment_name="qwen3moe_30b_lora_sglang_${TIMESTAMP}"
train_dir="outputs/${project_name}/${experiment_name}/"
mkdir -p "$train_dir"
export TENSORBOARD_DIR="${train_dir}/tensorboard_log/"
export VERL_FILE_LOGGER_PATH="${train_dir}/metrics.jsonl"

# --- AgentFlow reward env ---
export AGENTFLOW_ROOT="${AGENTFLOW_ROOT:-$(dirname "$PROJECT_DIR")/AgentFlow}"
export SANDBOX_SERVER_URL="${SANDBOX_SERVER_URL:-http://127.0.0.1:18890}"
export RESOURCE_TYPES="${RESOURCE_TYPES:-unified_finance}"
export REWARD_MAX_TURNS="${REWARD_MAX_TURNS:-15}"

# --- LoRA ---
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-64}

# --- GRPO hyperparams ---
max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 4))
max_token_len_per_gpu=$((max_prompt_length + max_response_length))

# --- Verify data ---
if [ ! -f "$TRAIN_FILE" ]; then
    echo "ERROR: Training data not found at $TRAIN_FILE"
    echo "Run: python data_preprocess.py --qa_file ... --traj_file ... --output_dir data/"
    exit 1
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size=128 \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=${LORA_RANK} \
    actor_rollout_ref.model.lora_alpha=${LORA_ALPHA} \
    actor_rollout_ref.model.target_modules=all-linear \
    +actor_rollout_ref.model.lora.merge=True \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${max_token_len_per_gpu} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${max_token_len_per_gpu} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${max_token_len_per_gpu} \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    algorithm.use_kl_in_reward=False \
    reward.custom_reward_function.path="$REWARD_FN_PATH" \
    reward.custom_reward_function.name=compute_score \
    trainer.critic_warmup=0 \
    trainer.logger='["console","tensorboard","file"]' \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${experiment_name}" \
    trainer.default_local_dir="${train_dir}" \
    trainer.n_gpus_per_node=${NGPUS} \
    trainer.nnodes=${NNODES} \
    trainer.val_before_train=False \
    trainer.save_freq=50 \
    trainer.test_freq=10 \
    trainer.total_epochs=10 \
    trainer.resume_mode=auto \
    "$@" \
    2>&1 | tee "${train_dir}/train_log.txt"
