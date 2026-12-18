#!/bin/bash
# 单卡调试入口（等价于 .vscode/launch.json 的 \"Debug main.py (1 GPU rank0)\"）
set -e

export CUDA_VISIBLE_DEVICES=4
export TOKENIZERS_PARALLELISM=false
export MASTER_ADDR=127.0.0.1
# 端口可被占用，默认 29500，可用 MASTER_PORT=295xx bash scripts/single_train.sh 覆盖
export MASTER_PORT=${MASTER_PORT:-29500}
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1

source /root/vrf/bin/activate
cd "$(dirname "$0")/.."

exec python -u main.py \
  --config configs/train_qwen.yaml \
  --local_rank=0
