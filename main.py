import argparse
import json

import os
import torch
import torchvision.transforms as T
import deepspeed
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer, AutoProcessor

from utils.utils import load_config, build_qa_batch
from data.vqa_v2 import VQADataset
from models.qwen_adapter import VRFQwen
from trainers.base_trainer import compute_reversibility_loss

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/train_qwen.yaml')
    parser.add_argument('--local_rank', type=int, default=-1)
    args = parser.parse_args()

    config = load_config(args.config)
    torch.manual_seed(config['training']['seed'])

    model = VRFQwen(
        qwen_model_name=config['model']['qwen_model_name'],
        vrf_config=config['vrf'],
        lora_config=config['model'],
    )

    processor = AutoProcessor.from_pretrained(
        config['model']['qwen_model_name'],
        trust_remote_code=True,
    )
    processor.image_processor.min_pixels = 448 * 448   # 200704
    processor.image_processor.max_pixels = 448 * 448
    
    # trainable = [p for p in model.parameters() if p.requires_grad]
    # 替换原来的 trainable = [p for p in model.parameters() if p.requires_grad]
    vit_params, other_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("qwen.model.visual."):
            vit_params.append(p)
        else:
            other_params.append(p)

    trainable = [
        {"params": other_params, "lr": config['training']['lr']},
        {"params": vit_params, "lr": float(config['training']['lr']) * 0.1},  # ViT 用更小学习率
    ]
    ds_config = json.load(open(config['deepspeed']['config_path']))

    model_engine, optimizer, _, _ = deepspeed.initialize(
        args=args,
        model=model,
        model_parameters=trainable,
        config=ds_config,
    )
    device = model_engine.device

    # wandb：只在 rank0 记录
    use_wandb = model_engine.local_rank == 0
    if use_wandb:
        import wandb
        exp_tag = config['output']['output_dir'].rstrip('/').split('/')[-1]
        wandb.init(
            project="vrf-qwen",
            config=config,
            name=f"{exp_tag}-" +
                f"{config['model']['qwen_model_name'].split('/')[-1]}-" +
                f"lr{config['training']['lr']}-rev{config['training']['lambda_rev']}",
        )
    transform = T.Compose([
        T.Resize((config['data']['image_size'], config['data']['image_size'])),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = VQADataset(
        config['data']['data_root'],
        config['data']['ann_file'],
        config['data']['ques_file'],
        processor=processor,
        max_length=32,
    )
    sampler = DistributedSampler(dataset, shuffle=True)
    dataloader = DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        sampler=sampler,
        num_workers=config['data']['num_workers'],
        pin_memory=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(config['model']['qwen_model_name'])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for epoch in range(config['training']['epochs']):
        sampler.set_epoch(epoch)
        model_engine.train()
        for step, (pixel_values, image_grid_thw, questions, answers) in enumerate(dataloader):
            pixel_values = pixel_values.to(device)
            image_grid_thw = image_grid_thw.to(device) if image_grid_thw is not None else None
            
            input_ids, attention_mask, labels = build_qa_batch(
                questions, answers, tokenizer, processor, device, max_len=512,
                num_visual_tokens=config["vrf"]["output_tokens"])

            outputs, phi_0, phi_T, F = model_engine(
                pixel_values=pixel_values,
                grid_thw=image_grid_thw,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            lm_loss = outputs.loss
            rev_loss, metrics = compute_reversibility_loss(
                phi_0, phi_T, F, model_engine.module.vrf_resampler
            )
            loss = lm_loss + config['training']['lambda_rev'] * rev_loss

            model_engine.backward(loss)
            # model_engine.clip_grad_norm_(config['training']['max_grad_norm'])
            model_engine.step()

            if step % config['output']['log_every'] == 0 and model_engine.local_rank == 0:
                global_step = (epoch * len(dataloader) + step) // ds_config["gradient_accumulation_steps"]
                metrics_log = {
                    "loss": loss.item(),
                    "lm_loss": lm_loss.item(),
                    "rev_loss": rev_loss.item(),
                    "psnr": metrics["psnr"],
                    "lr": model_engine.optimizer.param_groups[0]["lr"],
                }
                print(f"ep{epoch} step{step} " +
                      " ".join(f"{k}={v:.4f}" for k, v in metrics_log.items()))
                if use_wandb:
                    wandb.log(metrics_log, step=global_step)


        if (epoch + 1) % config['output']['save_every'] == 0:
            ckpt_dir = f"{config['output']['output_dir']}/epoch{epoch+1}"
            model_engine.save_checkpoint(ckpt_dir)          # DeepSpeed 全量分片，用于续训

            if model_engine.local_rank == 0:
                if config['model'].get('use_lora', False):
                    # 只存可训练张量：LoRA + resampler + adapter
                    trainable = {n for n, p in model_engine.module.named_parameters()
                                if p.requires_grad}
                    sd = {k: v.detach().cpu()
                        for k, v in model_engine.module.state_dict().items()
                        if k in trainable}
                    out = f"{config['output']['output_dir']}/ckpt/vrf_lora_epoch{epoch+1}.pt"
                else:
                    # 原行为：只存 VRF 相关张量
                                        # 原行为：只存 VRF 相关张量 + ViT（若 ViT 被解冻并训练）
                    sd = {k: v.detach().cpu()
                        for k, v in model_engine.module.state_dict().items()
                        if k.startswith(('vrf_resampler', 'token_adapter', 'qwen.model.visual'))}
                    out = f"{config['output']['output_dir']}/ckpt/vrf_epoch{epoch+1}.pt"

                os.makedirs(os.path.dirname(out), exist_ok=True)
                torch.save(sd, out)
                print(f"[ckpt] saved {len(sd)} tensors -> {out}")

    if use_wandb:
        wandb.finish()

if __name__ == "__main__":
    main()