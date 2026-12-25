import torch
import torch.nn as nn
from transformers import Qwen2VLForConditionalGeneration
from .vrf.resampler import VRFResampler


class VRFQwen(nn.Module):
    def __init__(self, qwen_model_name="Qwen/Qwen2-VL-7B-Instruct", vrf_config=None, lora_config=None):
        super().__init__()
        self.qwen = Qwen2VLForConditionalGeneration.from_pretrained(
            qwen_model_name,
            torch_dtype=torch.bfloat16,
        )
        # 冻结所有参数

        freeze_llm = lora_config.get("freeze_llm", False)
        freeze_vision= lora_config.get("freeze_vision", False)
        for param in self.qwen.parameters():
            param.requires_grad = not freeze_llm
        for param in self.qwen.visual.parameters():
                param.requires_grad = not freeze_vision

        # 可选：只对 LLM 挂 LoRA，视觉塔不动
        if lora_config and lora_config.get("use_lora", False):
            from peft import LoraConfig,get_peft_model
            lc = LoraConfig(
                            r=lora_config.get("lora_r", 16),
                            lora_alpha=lora_config.get("lora_alpha", 32),
                            lora_dropout=lora_config.get("lora_dropout", 0.05),
                            target_modules=lora_config["lora_target_modules"],
                            bias="none",
                            task_type="CAUSAL_LM",
                        )
            self.qwen = get_peft_model(self.qwen, lc)
            self.qwen.print_trainable_parameters()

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

        # self.token_adapter = nn.Sequential(
        #     nn.Linear(vrf_config['hidden_dim'], self.qwen.config.hidden_size),
        #     nn.GELU(),
        #     nn.Linear(self.qwen.config.hidden_size, self.qwen.config.hidden_size),
        # )

    def forward(self, pixel_values, grid_thw=None,
                input_ids=None, attention_mask=None, labels=None):
        # 1. 提取 ViT 特征
        # with torch.no_grad():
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

        # 赋予旋转位置编码
        B = visual_tokens.shape[0]
        n = visual_tokens.shape[1]
        ph = int(n ** 0.5)
        while n % ph: ph -= 1
        pw = n // ph
        fake_grid = torch.tensor([[1, 2 * ph, 2 * pw]], device=input_ids.device,
                                dtype=torch.long).repeat(B, 1)
        visual_embeds = self.token_adapter(visual_tokens)     # [B,N,llm_dim]

        # 3. 准备输入嵌入
        # text_embeds = self.qwen.get_input_embeddings()(input_ids)
        # inputs_embeds = torch.cat([visual_embeds, text_embeds], dim=1)
        text_embeds = self.qwen.get_input_embeddings()(input_ids)
        img_mask = (input_ids == 151655)          # [B, L]
        inputs_embeds = text_embeds.clone()
        inputs_embeds[img_mask] = visual_embeds.reshape(-1, text_embeds.size(-1)).to(text_embeds.dtype)
        full_mask = attention_mask

        position_ids, _ = self.qwen.model.get_rope_index(
            input_ids=input_ids, image_grid_thw=fake_grid, attention_mask=full_mask)

        # 4. LLM 前向（模型主干，不自带交叉熵；loss 由 labels 交给完整模型计算）
        outputs = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            position_ids=position_ids,
            labels=labels,
            return_dict=True,
        )
        return outputs, phi_0, phi_T, F
