CUDA_VISIBLE_DEVICES=0 /root/vrf/bin/python eval/eval_val.py \
 --config configs/experiment/exp15_remove_layernorm.yaml --mode vrf \
 --ckpt /data/output/qwen_vrf_256_exp15_remove_layernorm/ckpt/vrf_epoch2.pt \
 --num 1000 --out /data/output/qwen_vrf_256_exp15_remove_layernorm/eval_val_exp15_n1000.jsonl
