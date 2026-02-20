#!/bin/bash
x=512
y=$((8 * x))

set -ex

export PYTHONBUFFERED=16
export CUDA_VISIBLE_DEVICES=3,4,5,6,7
TRAINING_GPU=1

TRAIN_ONLY_RUNS=${TRAIN_ONLY_RUNS:-1}
NUM_ROLLOUTS=${NUM_ROLLOUTS:-1}
ROLLOUT_DATA_PATH=${ROLLOUT_DATA_PATH:-/root/rlsys/slime/debug/rollout_{rollout_id}.pt}
TIMING_LOG_FILE=${TIMING_LOG_FILE:-/root/rlsys/slime/logs/qwen3_06b_train_async_timing.jsonl}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/qwen3-0.6B.sh"

CKPT_ARGS=(
   --hf-checkpoint /root/Qwen3-0.6B
   --ref-load /root/Qwen3-0.6B_torch_dist
   --load /root/Qwen3-0.6B_slime/
   --save /root/Qwen3-0.6B_slime/
   --save-interval 20
)

TRAIN_ARGS=(
   --load-debug-rollout-data "${ROLLOUT_DATA_PATH}"
   --num-rollout "${NUM_ROLLOUTS}"
   --rollout-batch-size "$x"
   --n-samples-per-prompt 8
   --global-batch-size "$y"
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --use-dynamic-batch-size
   --max-tokens-per-gpu 9216
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus ${TRAINING_GPU} --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\"
  }
}"

for ((run_idx = 1; run_idx <= TRAIN_ONLY_RUNS; run_idx++)); do
  echo "Starting train-only run ${run_idx}/${TRAIN_ONLY_RUNS}"
  ray job submit --address="http://127.0.0.1:8265" \
     --runtime-env-json="${RUNTIME_ENV_JSON}" \
     -- python3 train_only.py \
     --actor-num-nodes 1 \
     --actor-num-gpus-per-node $TRAINING_GPU \
     --training-timing-log-file "${TIMING_LOG_FILE}" \
     "${MODEL_ARGS[@]}" \
     "${CKPT_ARGS[@]}" \
     ${TRAIN_ARGS[@]} \
     ${OPTIMIZER_ARGS[@]} \
     ${GRPO_ARGS[@]} \
     ${DISTRIBUTED_ARGS[@]} \
     ${PERF_ARGS[@]} \
     ${MISC_ARGS[@]}
done

