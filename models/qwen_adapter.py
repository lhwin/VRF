import torch
import torch.nn as nn
from transformers import Qwen2VLForConditionalGeneration
from .vrf.resampler import VRFResampler


class VRFQwen(nn.Module):
    def __init__(self, qwen_model_name="Qwen/Qwen2-VL-7B-Instruct", vrf_config=None):
        super().__init__()
        self.qwen = Qwen2VLForConditionalGeneration.from_pretrained(
            qwen_model_name,
            torch_dtype=torch.bfloat16,
        )
        # 冻结所有参数
        for param in self.qwen.parameters():
            param.requires_grad = False

        # 视觉编码器
        self.vision_encoder = self.qwen.visual

        # VRF 重采样器
        if vrf_config is None:
            vrf_config = {}
        vrf_config = dict(vrf_config)
        vrf_config.setdefault('vit_dim', self.vision_encoder.config.hidden_size)
        self.vrf_resampler = VRFResampler(**vrf_config)

        # 将 VRF 的 token 投影到 LLM 的嵌入维度
        self.token_adapter = nn.Linear(
            vrf_config['hidden_dim'],
            self.qwen.config.hidden_size
        )

    def forward(self, pixel_values, grid_thw=None,
                input_ids=None, attention_mask=None, labels=None):
        # 1. 提取 ViT 特征
        with torch.no_grad():
            pixel_values = pixel_values.to(dtype=torch.bfloat16)          # [B, Np, 1176]
            grid = grid_thw.to(torch.int64).reshape(-1, 3)                 # [B,3]
            B, Np, D = pixel_values.shape
            F = self.vision_encoder(
                pixel_values.reshape(B * Np, D),   # 所有图的 patch 拼一起
                grid_thw=grid,                    # 每行对应一张图
            )                                     # [B*tokens_per_img, hidden]
            tokens_per_img = F.shape[0] // B
            F = F.reshape(B, tokens_per_img, -1)   # 给 resampler 用


        # 2. VRF 处理
        visual_tokens, phi_0, phi_T = self.vrf_resampler(F)  # [B,N,C]
        visual_embeds = self.token_adapter(visual_tokens)     # [B,N,llm_dim]

        # 3. 准备输入嵌入
        text_embeds = self.qwen.get_input_embeddings()(input_ids)
        inputs_embeds = torch.cat([visual_embeds, text_embeds], dim=1)

        if attention_mask is not None:
            vmask = torch.ones(
                visual_embeds.shape[:2], dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            full_mask = torch.cat([vmask, attention_mask], dim=1)
        else:
            full_mask = torch.ones(
                inputs_embeds.shape[:2], dtype=torch.long,
                device=inputs_embeds.device,
            )

        if labels is not None:
            vlabels = torch.full(
                visual_embeds.shape[:2], -100, dtype=labels.dtype,
                device=labels.device,
            )
            labels = torch.cat([vlabels, labels], dim=1)

        # 4. LLM 前向（模型主干，不自带交叉熵；loss 由 labels 交给完整模型计算）
        outputs = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            labels=labels,
            return_dict=True,
        )
        return outputs, phi_0, phi_T, F
