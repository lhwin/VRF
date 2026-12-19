import argparse
import json

import torch
import torchvision.transforms as T
import deepspeed
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer, AutoProcessor

from utils.utils import load_config
from data.vqa_v2 import VQADataset
from models.qwen_adapter import VRFQwen
from trainers.base_trainer import compute_reversibility_loss


def build_qa_batch(questions, answers, tokenizer, device, max_len=64):
    """把 QA 拼成一条序列：labels 只对答案部分计 loss，padding 为 -100。"""
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    seqs, labs = [], []
    for q, a in zip(questions, answers):
        q_ids = tokenizer(q, add_special_tokens=False).input_ids
        a_ids = tokenizer(a, add_special_tokens=False).input_ids
        ids = (q_ids + a_ids + [eos_id])[:max_len]
        lab = ([-100] * len(q_ids) + a_ids + [eos_id])[:max_len]
        seqs.append(ids)
        labs.append(lab)

    L = max(len(x) for x in seqs)
    input_ids, labels, attn = [], [], []
    for ids, lab in zip(seqs, labs):
        n = L - len(ids)
        input_ids.append(ids + [pad_id] * n)
        labels.append(lab + [-100] * n)
        attn.append([1] * len(ids) + [0] * n)
    return (
        torch.tensor(input_ids, device=device),
        torch.tensor(attn, device=device),
        torch.tensor(labels, device=device),
    )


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
    )

    processor = AutoProcessor.from_pretrained(
        config['model']['qwen_model_name'],
        trust_remote_code=True,
    )
    processor.image_processor.min_pixels = 448 * 448   # 200704
    processor.image_processor.max_pixels = 448 * 448
    
    trainable = [p for p in model.parameters() if p.requires_grad]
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
        wandb.init(
            project="vrf-qwen",
            config=config,
            name=f"{config['model']['qwen_model_name'].split('/')[-1]}-" +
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
                questions, answers, tokenizer, device, max_len=64)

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
            model_engine.save_checkpoint(ckpt_dir)

    if use_wandb:
        wandb.finish()

if __name__ == "__main__":
    main()