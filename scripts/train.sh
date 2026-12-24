#!/bin/bash
set -e
export WANDB_MODE=offline

export CUDA_VISIBLE_DEVICES=0,1,2,3
export TOKENIZERS_PARALLELISM=false

deepspeed --master_port=32284 --num_gpus=4 main.py \
  --config configs/experiment/exp14_visual_scale_fix.yaml \
