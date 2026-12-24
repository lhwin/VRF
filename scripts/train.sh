#!/bin/bash
set -e
export WANDB_MODE=offline

export CUDA_VISIBLE_DEVICES=0,1,2,3
export TOKENIZERS_PARALLELISM=false

deepspeed --master_port=32274 --num_gpus=4 main.py \
  --config configs/experiment/exp13_vit_unfreeze_grouped_lr.yaml \
