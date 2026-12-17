import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoProcessor
from .vrf.resampler import VRFResampler

class VRFQwen(nn.Module):
    def __init__(self, qwen_model_name="Qwen/Qwen2-VL-7B-Instruct", 
                 vrf_config=None):
        super().__init__()
        # 加载原始QwenVL模型
        self.qwen = AutoModelForCausalLM.from_pretrained(
            qwen_model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        # 冻结所有参数
        for param in self.qwen.parameters():
            param.requires_grad = False

        # 获取视觉编码器（ViT）
        self.vision_encoder = self.qwen.get_vision_model()

        # VRF重采样器
        if vrf_config is None:
            vrf_config = {
                'hidden_dim': 256,
                'vit_dim': self.vision_encoder.config.hidden_size,
                'output_tokens': 64,
                'ode_steps': 5,
                'dt': 0.2,
                'pool_size': 8
            }
        self.vrf_resampler = VRFResampler(**vrf_config)

        # 将VRF的token投影到LLM的嵌入维度
        self.token_adapter = nn.Linear(
            vrf_config['hidden_dim'],
            self.qwen.config.hidden_size
        )

    def forward(self, images, input_ids=None, attention_mask=None, labels=None):
        """
        Args:
            images: 原始图像 [B,3,H,W]
            input_ids: 文本token [B,seq_len]
        Returns:
            outputs: 语言模型输出
        """
        # 1. 提取ViT特征
        with torch.no_grad():
            vision_outputs = self.vision_encoder(images)
            F = vision_outputs.last_hidden_state  # [B,H,W,D]

        # 2. VRF处理
        visual_tokens, phi_0, phi_T = self.vrf_resampler(F)  # [B,N,C]
        visual_embeds = self.token_adapter(visual_tokens)     # [B,N,llm_dim]

        # 3. 准备输入嵌入
        if input_ids is not None:
            text_embeds = self.qwen.get_input_embeddings()(input_ids)
            # 拼接视觉和文本嵌入（简化：假设视觉在前）
            inputs_embeds = torch.cat([visual_embeds, text_embeds], dim=1)
            attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device)
        else:
            inputs_embeds = visual_embeds
            attention_mask = torch.ones(visual_embeds.shape[:2], dtype=torch.long, device=visual_embeds.device)

        # 4. LLM前向
        outputs = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )
        return outputs, phi_0, phi_T