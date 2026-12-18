#!/bin/bash
set -e
export CUDA_VISIBLE_DEVICES=4,5,6,7
export TOKENIZERS_PARALLELISM=false

deepspeed --num_gpus=4 main.py \
  --config configs/train_qwen.yaml \
