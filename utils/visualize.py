import matplotlib.pyplot as plt
import torch

def plot_field_evolution(phi_0, phi_T, save_path=None):
    """
    可视化初始场和稳态场的空间能量分布。
    Args:
        phi_0: [B,H,W,C]
        phi_T: [B,H,W,C]
    """
    # 取第一个样本
    phi0 = phi_0[0].detach().cpu()
    phiT = phi_T[0].detach().cpu()
    # 计算每个位置的平均能量（L2范数）
    energy0 = torch.norm(phi0, dim=-1)  # [H,W]
    energyT = torch.norm(phiT, dim=-1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im0 = axes[0].imshow(energy0, cmap='viridis')
    axes[0].set_title('Initial Field Energy')
    axes[0].axis('off')
    im1 = axes[1].imshow(energyT, cmap='viridis')
    axes[1].set_title('Steady-State Field Energy')
    axes[1].axis('off')
    fig.colorbar(im0, ax=axes[0])
    fig.colorbar(im1, ax=axes[1])

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()