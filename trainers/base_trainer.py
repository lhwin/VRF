import torch
import torch.nn.functional as F

def compute_reversibility_loss(phi_0, phi_T, F_, resampler):
    tokens = resampler.field_to_tokens(phi_T)
    F_recon = resampler.decode_vit(tokens)
    if F_recon.shape[1] != F_.shape[1]:
        side_h, side_w = phi_0.shape[1:3]
        F_target = F_.transpose(1, 2).reshape(
            F_.shape[0], F_.shape[2], side_h, side_w
        )
        F_target = F.adaptive_avg_pool2d(
            F_target, (resampler.pool_size, resampler.pool_size)
        ).flatten(2).transpose(1, 2)
    else:
        F_target = F_
    loss_vit_recon = F.mse_loss(F_recon, F_target)
    # 盲逆向仅作诊断，不参与主损失。
    phi_0_blind = resampler.inverse_ode(phi_T, F=None, reverse=True)
    loss_reverse_blind = F.mse_loss(phi_0_blind, phi_0)
    psnr_recon = 10 * torch.log10(1.0 / (loss_vit_recon + 1e-8))
    psnr_reverse = 10 * torch.log10(1.0 / (loss_reverse_blind + 1e-8))
    return loss_vit_recon, {
        "psnr": psnr_recon.item(),
        "loss_vit_recon": loss_vit_recon.item(),
        "loss_reverse_blind": loss_reverse_blind.item(),
        "psnr_reverse": psnr_reverse.item(),
    }
