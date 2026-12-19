import torch
import torch.nn as nn

class RevODESolver(nn.Module):
    """
    可逆ODE求解器：使用固定步数欧拉法，支持正向和逆向演化。
    """
    def __init__(self, dynamics, steps=5, dt=0.2):
        super().__init__()
        self.dynamics = dynamics
        self.steps = steps
        self.dt = dt

    def forward(self, phi_0, F, reverse=False):
        """
        Args:
            phi_0: 初始场 [B,H,W,C]
            F: 图像特征 [B,H,W,D]
            reverse: 是否逆向演化
        Returns:
            phi_T: 演化后的场
        """
        dt = -self.dt if reverse else self.dt
        # B, HW, C = phi_0.shape
        # side = int(HW**0.5)
        # phi_0 = phi_0.view(B, side, side, C)
        phi = phi_0
        for _ in range(self.steps):
            dphi = self.dynamics(phi, F)
            phi = phi + dt * dphi
        return phi