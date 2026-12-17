import torch
import torch.nn.functional as F

def compute_psnr(phi_0, phi_0_recon):
    """计算峰值信噪比"""
    mse = F.mse_loss(phi_0, phi_0_recon)
    psnr = 10 * torch.log10(1.0 / (mse + 1e-8))
    return psnr.item()

def compute_information_retention(phi_0, phi_T, F, resampler):
    """计算信息保留率（通过逆向重构质量）"""
    phi_0_recon = resampler.forward_ode(phi_T, F, reverse=True)
    psnr = compute_psnr(phi_0, phi_0_recon)
    return psnr