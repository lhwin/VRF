import torch
import torch.nn as nn
from .dynamics import FieldDynamics
from .ode_solver import RevODESolver

class VRFResampler(nn.Module):
    """
    视觉共振场重采样器：将ViT特征图通过可逆场演化转换为视觉token。
    """
    def __init__(self, 
                 hidden_dim=256,
                 vit_dim=1024,
                 output_tokens=64,
                 ode_steps=5,
                 dt=0.2,
                 pool_size=8,
                 diffusion_weight=0.5,
                 mlp_weight=0.5,
                 use_hamiltonian=False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.vit_dim = vit_dim
        self.output_tokens = output_tokens
        if pool_size ** 2 != output_tokens:
            raise ValueError(
                f"pool_size^2 ({pool_size ** 2}) != output_tokens ({output_tokens})"
            )
        self.pool_size = pool_size

        # 初始场投影：将ViT特征映射到场空间
        self.field_proj = nn.Sequential(
            nn.Linear(vit_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

        # 场动力学
        if use_hamiltonian:
            # 哈密顿版本需要额外处理，这里简化，仍使用标准动力学
            self.dynamics = FieldDynamics(hidden_dim, vit_dim, diffusion_weight, mlp_weight)
        else:
            self.dynamics = FieldDynamics(hidden_dim, vit_dim, diffusion_weight, mlp_weight)

        # 独立逆向动力学，仅用于盲逆向诊断。
        self.inverse_dynamics = FieldDynamics(hidden_dim, vit_dim, diffusion_weight, mlp_weight)

        # ODE求解器
        self.ode_solver = RevODESolver(self.dynamics, steps=ode_steps, dt=dt)
        self.inverse_ode_solver = RevODESolver(self.inverse_dynamics, steps=ode_steps, dt=dt)
        self.field_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(),
            nn.Linear(hidden_dim * 2, vit_dim)
        )

        # 场 -> token 转换
        self.token_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

    # def init_field(self, F):
    #     """从ViT特征初始化场 ϕ_0"""
    #     phi_0 = self.field_proj(F)  # [B,H,W,C]
    #     return phi_0

    def init_field(self, F):
        phi_0 = self.field_proj(F)          # [B, N, C]
        B, N, C = phi_0.shape
        side = int(N ** 0.5)                # 256 -> 16
        return phi_0.view(B, side, side, C) # [B, H, W, C]

    def forward_ode(self, phi_0, F, reverse=False):
        """执行场演化"""
        phi_T = self.ode_solver(phi_0, F, reverse=reverse)
        return phi_T

    def inverse_ode(self, phi_0, F=None, reverse=False):
        return self.inverse_ode_solver(phi_0, F, reverse=reverse)

    def field_to_tokens(self, phi_T):
        """将稳态场转换为固定数量的token"""
        B, H, W, C = phi_T.shape
        # 输出 token 数由 output_tokens 决定：把它分解成尽量接近方形的 (ph, pw) 网格
        n = self.output_tokens
        ph = int(n ** 0.5)
        while n % ph:
            ph -= 1
        pw = n // ph
        phi_pooled = nn.functional.adaptive_avg_pool2d(
            phi_T.permute(0, 3, 1, 2),  # [B,C,H,W]
            (ph, pw)
        )  # [B,C,ph,pw]
        phi_pooled = phi_pooled.permute(0, 2, 3, 1)  # [B,ph,pw,C]
        tokens = phi_pooled.reshape(B, -1, C)  # [B, output_tokens, C]
        # 可选：通过线性层调整维度
        tokens = self.token_proj(tokens)  # [B, N, hidden_dim]
        return tokens

    def decode_vit(self, tokens):
        return self.field_decoder(tokens)

    def forward(self, F):
        """
        完整前向：输入ViT特征，输出视觉token
        Args:
            F: [B,H,W,D] ViT特征图
        Returns:
            tokens: [B,N,hidden_dim]
            phi_0: 初始场（用于可逆性损失）
            phi_T: 稳态场（用于可视化）
        """
        phi_0 = self.init_field(F)
        phi_T = self.forward_ode(phi_0, F)
        tokens = self.field_to_tokens(phi_T)
        return tokens, phi_0, phi_T