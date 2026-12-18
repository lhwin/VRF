import torch
import torch.nn as nn

class FieldDynamics(nn.Module):
    """
    场动力学函数 f_θ(ϕ, F)，计算 dϕ/dt
    """
    def __init__(self, hidden_dim=256, vit_dim=1024, diffusion_weight=0.5, mlp_weight=0.5):
        super().__init__()
        self.diffusion_weight = diffusion_weight
        self.mlp_weight = mlp_weight

        # 图像力注入：交叉注意力
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            kdim=vit_dim,
            vdim=vit_dim,
            batch_first=False  # 我们手动处理维度
        )

        # 内部扩散（卷积平滑）
        self.diffusion = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )

        # 自相互作用（非线性共振）
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )

    def init_field(self, F):
        """从ViT特征初始化场 ϕ_0"""
        phi_0 = self.field_proj(F)          # [B, N, C]
        B, N, C = phi_0.shape
        side = int(N ** 0.5)               # 256 -> 16
        phi_0 = phi_0.view(B, side, side, C)  # [B, H, W, C]
        return phi_0


    def forward(self, phi, F):
        """
        Args:
            phi: 当前场 [B, H, W, C]
            F: ViT特征 [B, H, W, D]
        Returns:
            dphi_dt: 场变化率 [B, H, W, C]
        """
        # B, HW, C = phi.shape
        # side = int(HW ** 0.5) 
        # phi = phi.view(B, side, side, C)  # [B,H,W,C]
        B, H, W, C = phi.shape

        # 1. 图像力注入（交叉注意力）
        # 将 B,H,W 合并为序列
        phi_flat = phi.view(B, H*W, C).transpose(0, 1)  # [H*W, B, C]
        F_flat = F.view(B, H*W, -1).transpose(0, 1)     # [H*W, B, D]
        attn_out, _ = self.cross_attn(
            query=phi_flat,
            key=F_flat,
            value=F_flat
        )  # [H*W, B, C]
        attn_out = attn_out.transpose(0, 1).view(B, H, W, C)  # [B,H,W,C]

        # 2. 扩散项
        phi_perm = phi.permute(0, 3, 1, 2)  # [B,C,H,W]
        diff_out = self.diffusion(phi_perm).permute(0, 2, 3, 1)  # [B,H,W,C]

        # 3. 非线性共振
        mlp_out = self.mlp(phi)  # [B,H,W,C]

        # 综合
        dphi_dt = attn_out + self.diffusion_weight * diff_out + self.mlp_weight * mlp_out
        return dphi_dt