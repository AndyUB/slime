#!/bin/bash

# ROLLOUT_BATCH_SIZES=(8 32 64 128)
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROLLOUT_BATCH_SIZES=(8 64 128)

for bs in "${ROLLOUT_BATCH_SIZES[@]}"; do
  bash "$SCRIPT_DIR/run-qwen3-06B-rollout.sh "$bs"
done
