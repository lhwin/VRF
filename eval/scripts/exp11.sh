CUDA_VISIBLE_DEVICES=0 /root/vrf/bin/python eval/eval_val.py \
--config configs/train_qwen.yaml --mode vrf \
--ckpt /data/output/qwen_vrf_256_vit01/ckpt/vrf_epoch2.pt \
--num 1000 --out /data/output/qwen_vrf_256_vit01/eval_val_exp11_n1000.jsonl