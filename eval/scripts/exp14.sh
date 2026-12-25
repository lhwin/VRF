CUDA_VISIBLE_DEVICES=0 /root/vrf/bin/python eval/eval_val.py \
 --config configs/train_qwen.yaml --mode vrf \
 --ckpt /data/output/qwen_vrf_256_exp14_visual_scale_fix/ckpt/vrf_epoch2.pt \
 --num 1000 --out /data/output/qwen_vrf_256_close_pool/eval_val_exp12_n1000.jsonl