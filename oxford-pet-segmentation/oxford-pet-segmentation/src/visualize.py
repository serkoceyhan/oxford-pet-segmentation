"""
Görselleştirme yardımcıları: tahmin, ground truth ve hata haritalarını çizer.
"""

from typing import Optional, List

import numpy as np
import matplotlib.pyplot as plt
import torch

from .transforms import denormalize


def overlay_mask(image: np.ndarray, mask: np.ndarray, color=(255, 0, 0), alpha=0.4) -> np.ndarray:
    """RGB görüntü üzerine maskeyi yarı saydam olarak bindirir."""
    overlay = image.copy().astype(np.float32)
    mask_color = np.zeros_like(overlay)
    mask_color[mask > 0] = np.array(color, dtype=np.float32)
    out = (1 - alpha) * overlay + alpha * mask_color
    return np.clip(out, 0, 255).astype(np.uint8)


def visualize_prediction(
    image: torch.Tensor,
    target: torch.Tensor,
    prediction: torch.Tensor,
    output_path: Optional[str] = None,
    title: Optional[str] = None,
) -> plt.Figure:
    """
    Tek bir örnek için görüntü + ground truth + tahmin + fark gösterir.

    Args:
        image: Normalize edilmiş tensör [3, H, W]
        target: İkili maske [H, W]
        prediction: İkili maske [H, W]
        output_path: Verilirse PNG olarak kaydedilir.
        title: Pencere başlığı.
    """
    img_denorm = denormalize(image.cpu()).numpy().transpose(1, 2, 0)
    img_denorm = np.clip(img_denorm * 255, 0, 255).astype(np.uint8)
    target_np = target.cpu().numpy()
    pred_np = prediction.cpu().numpy()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(img_denorm)
    axes[0].set_title("Girdi Görüntüsü")
    axes[0].axis("off")

    axes[1].imshow(target_np, cmap="gray")
    axes[1].set_title("Gerçek (Ground Truth)")
    axes[1].axis("off")

    axes[2].imshow(pred_np, cmap="gray")
    axes[2].set_title("Model Tahmini")
    axes[2].axis("off")

    # Hata haritası: FP=kırmızı, FN=mavi
    error = np.zeros((*pred_np.shape, 3), dtype=np.uint8)
    fp = (pred_np == 1) & (target_np == 0)
    fn = (pred_np == 0) & (target_np == 1)
    tp = (pred_np == 1) & (target_np == 1)
    error[fp] = [255, 0, 0]      # FP → kırmızı
    error[fn] = [0, 0, 255]      # FN → mavi
    error[tp] = [0, 200, 0]      # TP → yeşil
    axes[3].imshow(error)
    axes[3].set_title("Hata Haritası\n(yeşil=TP, kırmızı=FP, mavi=FN)")
    axes[3].axis("off")

    if title:
        fig.suptitle(title)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    val_mious: List[float],
    output_path: Optional[str] = None,
) -> plt.Figure:
    """Eğitim/doğrulama kayıp ve mIoU eğrilerini çizer."""
    epochs = range(1, len(train_losses) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_losses, label="Eğitim", marker="o", linewidth=2)
    axes[0].plot(epochs, val_losses, label="Doğrulama", marker="s", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Kayıp")
    axes[0].set_title("Eğitim ve Doğrulama Kaybı")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [m * 100 for m in val_mious], color="green",
                  marker="o", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mIoU (%)")
    axes[1].set_title("Doğrulama mIoU")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
        plt.close(fig)

    return fig
