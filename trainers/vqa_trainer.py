import torch
import torch.nn as nn
from tqdm import tqdm
from .base_trainer import compute_reversibility_loss

class VQATrainer:
    def __init__(self, model, optimizer, device='cuda', lambda_rev=0.1):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.lambda_rev = lambda_rev

    def train_epoch(self, dataloader, tokenizer):
        self.model.train()
        total_loss = 0
        total_lm_loss = 0
        total_rev_loss = 0
        pbar = tqdm(dataloader, desc="Training")
        for batch in pbar:
            images, questions, answers = batch
            images = images.to(self.device)
            # 使用tokenizer处理文本
            text_inputs = tokenizer(
                questions,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=32
            ).to(self.device)
            labels = tokenizer(
                answers,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=16
            ).input_ids.to(self.device)

            # 前向
            outputs, phi_0, phi_T = self.model(
                images=images,
                input_ids=text_inputs.input_ids,
                attention_mask=text_inputs.attention_mask,
                labels=labels
            )
            lm_loss = outputs.loss

            # 可逆性损失
            rev_loss, metrics = compute_reversibility_loss(
                phi_0, phi_T, 
                self.model.vision_encoder(images).last_hidden_state,
                self.model.vrf_resampler
            )

            # 总损失
            loss = lm_loss + self.lambda_rev * rev_loss

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.vrf_resampler.parameters(), 1.0)
            self.optimizer.step()

            # 记录
            total_loss += loss.item()
            total_lm_loss += lm_loss.item()
            total_rev_loss += rev_loss.item()
            pbar.set_postfix({
                'loss': loss.item(),
                'lm': lm_loss.item(),
                'rev': rev_loss.item(),
                'psnr': metrics['psnr']
            })

        avg_loss = total_loss / len(dataloader)
        avg_lm = total_lm_loss / len(dataloader)
        avg_rev = total_rev_loss / len(dataloader)
        return avg_loss, avg_lm, avg_rev