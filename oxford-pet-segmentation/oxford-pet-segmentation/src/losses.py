"""
İkili segmentasyon için kayıp fonksiyonları.

Bu çalışmada birleşik bir kayıp kullanılmıştır:
    L_total = α · L_BCE + (1 − α) · L_Dice

Burada α = 0.5 alınmıştır. BCE kaybı piksel-bazlı kararlılık sağlarken,
Dice kaybı sınıf dengesizliğine karşı dirençli bir bölge örtüşme ölçüsüdür.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice kaybı (Sudre et al., 2017).

    L_Dice = 1 − (2·Σyŷ + ε) / (Σy + Σŷ + ε)
    """

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Logitleri olasılığa çevir
        probs = torch.sigmoid(logits)

        # Shape garanti: [B, 1, H, W] veya [B, H, W]
        if probs.ndim == 4:
            probs = probs.squeeze(1)
        if targets.ndim == 4:
            targets = targets.squeeze(1)

        # Batch içinde her örnek için ayrı Dice hesapla, sonra ortala
        batch_size = probs.size(0)
        probs_flat = probs.view(batch_size, -1)
        targets_flat = targets.view(batch_size, -1).float()

        intersection = (probs_flat * targets_flat).sum(dim=1)
        union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """
    BCE + Dice birleşik kayıp.

    Args:
        bce_weight: BCE bileşeninin ağırlığı.
        dice_weight: Dice bileşeninin ağırlığı.
        smooth: Dice için sayısal kararlılık sabiti.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1e-6,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Targets'i logits ile aynı shape'e getir
        if targets.ndim == 3 and logits.ndim == 4:
            targets = targets.unsqueeze(1)

        bce_loss = self.bce(logits, targets.float())
        dice_loss = self.dice(logits, targets)

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class FocalLoss(nn.Module):
    """
    Focal kayıp (Lin et al., 2017) — Aşırı sınıf dengesizliği için alternatif.
    Bu çalışmada birincil olarak kullanılmamış; gelecekteki deneyler için
    bırakılmıştır.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 3 and logits.ndim == 4:
            targets = targets.unsqueeze(1)
        targets = targets.float()

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - pt).pow(self.gamma)
        alpha_weight = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        loss = alpha_weight * focal_weight * bce
        return loss.mean()


def build_loss(cfg: dict) -> nn.Module:
    """Konfigürasyondan kayıp fonksiyonu üretir."""
    return CombinedLoss(
        bce_weight=cfg.get("bce_weight", 0.5),
        dice_weight=cfg.get("dice_weight", 0.5),
        smooth=cfg.get("smooth", 1e-6),
    )
