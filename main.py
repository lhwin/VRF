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
            
            text = tokenizer(questions, return_tensors='pt', padding=True,
                             truncation=True, max_length=32).to(device)
            labels = tokenizer(answers, return_tensors='pt', padding=True,
                               truncation=True, max_length=16).input_ids.to(device)

            outputs, phi_0, phi_T, F = model_engine(
                pixel_values=pixel_values,
                grid_thw=image_grid_thw,
                input_ids=text.input_ids,
                attention_mask=text.attention_mask,
                labels=labels,
            )
            lm_loss = outputs.loss
            rev_loss, metrics = compute_reversibility_loss(
                phi_0, phi_T, F, model_engine.module.vrf_resampler
            )
            loss = lm_loss + config['training']['lambda_rev'] * rev_loss

            model_engine.backward(loss)
            model_engine.clip_grad_norm_(config['training']['max_grad_norm'])
            model_engine.step()

            if step % config['output']['log_every'] == 0 and model_engine.local_rank == 0:
                print(f"ep{epoch} step{step} loss={loss.item():.4f} "
                      f"lm={lm_loss.item():.4f} rev={rev_loss.item():.4f} "
                      f"psnr={metrics['psnr']:.1f}")

        if model_engine.local_rank == 0 and (epoch + 1) % config['output']['save_every'] == 0:
            ckpt_dir = f"{config['output']['output_dir']}/epoch{epoch+1}"
            model_engine.save_checkpoint(ckpt_dir)

if __name__ == "__main__":
    main()