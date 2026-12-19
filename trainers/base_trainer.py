import torch
import torch.nn.functional as F

def compute_reversibility_loss(phi_0, phi_T, F_, resampler):
    """
    计算可逆性损失：从稳态场逆向重构初始场，并计算MSE。
    """
    # 逆向演化 phi_
    phi_0_recon = resampler.forward_ode(phi_T, F_, reverse=True)
    loss_rev = F.mse_loss(phi_0_recon, phi_0)
    # 计算PSNR作为信息保真度指标
    psnr = 10 * torch.log10(1.0 / (loss_rev + 1e-8))
    return loss_rev, {"psnr": psnr.item()}