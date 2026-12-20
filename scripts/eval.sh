CUDA_VISIBLE_DEVICES=0 python -u eval/eval_vqa.py \
  --config configs/train_qwen.yaml \
  --mode "vrf" \
  --ckpt output/ckpt/vrf_epoch1.pt \
  --num 500