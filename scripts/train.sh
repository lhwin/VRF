#!/bin/bash
set -e
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TOKENIZERS_PARALLELISM=false

deepspeed --num_gpus=4 main.py \
  --config configs/train_qwen.yaml \
  --deepspeed_config configs/ds_zero2.json