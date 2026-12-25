CUDA_VISIBLE_DEVICES=0 /root/vrf/bin/python eval/eval_val.py \
 --config configs/experiment/exp14_visual_scale_fix.yaml --mode vrf \
 --ckpt /data/output/qwen_vrf_256_exp14_visual_scale_fix/ckpt/vrf_epoch2.pt \
 --num 1000 --out /data/output/qwen_vrf_256_exp14_visual_scale_fix/eval_val_exp14_n1000.jsonl
