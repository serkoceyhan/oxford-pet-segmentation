"""
Segmentasyon değerlendirme metrikleri.

Metrik tanımları Csurka ve arkadaşları (2013) ile Garcia-Garcia ve
arkadaşlarının (2018) derlemelerinden alınmıştır.

İçerikler:
    - mean_iou:        Ortalama Kesişim/Birleşim Oranı
    - dice_score:      Dice benzerlik katsayısı
    - pixel_accuracy:  Piksel doğruluğu
    - boundary_iou:    Sınır kalitesi (Cheng et al., 2021)
    - SegmentationMetrics:  Birden fazla metrik için biriktirici sınıf
"""

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================================
# Tekil görüntü için temel fonksiyonlar (numpy)
# ============================================================================
def confusion_components(
    pred: np.ndarray,
    target: np.ndarray,
) -> Dict[str, int]:
    """
    İkili maske çifti için TP, TN, FP, FN değerlerini hesaplar.
    Maskeler 0/1 değerli olmalı.
    """
    pred = pred.astype(bool)
    target = target.astype(bool)
    tp = int((pred & target).sum())
    tn = int((~pred & ~target).sum())
    fp = int((pred & ~target).sum())
    fn = int((~pred & target).sum())
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}


def pixel_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    """PA = (TP + TN) / (TP + TN + FP + FN)"""
    c = confusion_components(pred, target)
    total = c["TP"] + c["TN"] + c["FP"] + c["FN"]
    return (c["TP"] + c["TN"]) / max(total, 1)


def iou_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """IoU = TP / (TP + FP + FN)  (Jaccard indeksi)"""
    c = confusion_components(pred, target)
    return (c["TP"] + smooth) / (c["TP"] + c["FP"] + c["FN"] + smooth)


def mean_iou(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Sınıf başına IoU'nun ortalaması (ikili durumda 2 sınıf: 0 ve 1)."""
    fg_iou = iou_score(pred == 1, target == 1, smooth)
    bg_iou = iou_score(pred == 0, target == 0, smooth)
    return (fg_iou + bg_iou) / 2.0


def dice_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Dice = 2·TP / (2·TP + FP + FN)"""
    c = confusion_components(pred, target)
    return (2 * c["TP"] + smooth) / (2 * c["TP"] + c["FP"] + c["FN"] + smooth)


def boundary_iou(
    pred: np.ndarray,
    target: np.ndarray,
    dilation_ratio: float = 0.02,
    smooth: float = 1e-6,
) -> float:
    """
    Sınır-IoU metriği (Cheng et al., 2021).

    Maskelerin yalnızca sınır bölgesinde IoU hesaplanır.
    Sınır bölgesi, maskenin dilate edilmiş ve erode edilmiş hallerinin
    farkıyla tanımlanır.

    Args:
        pred, target: 0/1 değerli ikili maskeler [H, W]
        dilation_ratio: Görüntü diagonal'inin yüzdesi olarak dilation yarıçapı
    """
    import cv2

    h, w = target.shape
    img_diag = np.sqrt(h ** 2 + w ** 2)
    dilation = max(1, int(round(dilation_ratio * img_diag)))

    def boundary(mask: np.ndarray) -> np.ndarray:
        mask_uint = mask.astype(np.uint8)
        kernel = np.ones((3, 3), dtype=np.uint8)
        eroded = cv2.erode(mask_uint, kernel, iterations=dilation)
        return (mask_uint - eroded).astype(bool)

    pred_b = boundary(pred)
    target_b = boundary(target)

    intersection = (pred_b & target_b).sum()
    union = (pred_b | target_b).sum()
    return (intersection + smooth) / (union + smooth)


# ============================================================================
# Biriktirici sınıf (tüm batch'leri toplayıp final metrikleri verir)
# ============================================================================
class SegmentationMetrics:
    """
    Tüm test setinde metrikleri biriktirir.

    Kullanım:
        metrics = SegmentationMetrics()
        for batch in test_loader:
            preds, targets = ...
            metrics.update(preds, targets)
        results = metrics.compute()
    """

    def __init__(self):
        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0
        self.per_image_iou: List[float] = []
        self.per_image_dice: List[float] = []
        self.per_image_boundary_iou: List[float] = []

    def reset(self):
        self.__init__()

    @staticmethod
    def _logits_to_mask(logits: torch.Tensor, threshold: float = 0.5) -> np.ndarray:
        """Logits → ikili maske (numpy)."""
        probs = torch.sigmoid(logits)
        if probs.ndim == 4:
            probs = probs.squeeze(1)
        mask = (probs > threshold).cpu().numpy().astype(np.uint8)
        return mask

    def update(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        Bir batch'in metriklerini biriktir.

        Args:
            logits: Model çıktısı [B, 1, H, W] (sigmoid uygulanmamış)
            targets: Gerçek maskeler [B, H, W] veya [B, 1, H, W]
        """
        preds = self._logits_to_mask(logits)
        if targets.ndim == 4:
            targets = targets.squeeze(1)
        targets_np = targets.cpu().numpy().astype(np.uint8)

        for i in range(preds.shape[0]):
            p = preds[i]
            t = targets_np[i]
            c = confusion_components(p, t)
            self.tp += c["TP"]
            self.tn += c["TN"]
            self.fp += c["FP"]
            self.fn += c["FN"]
            self.per_image_iou.append(mean_iou(p, t))
            self.per_image_dice.append(dice_score(p, t))
            self.per_image_boundary_iou.append(boundary_iou(p, t))

    def compute(self) -> Dict[str, float]:
        """Tüm biriken örneklerden final metrikleri döndürür."""
        smooth = 1e-6
        total = self.tp + self.tn + self.fp + self.fn

        pa = (self.tp + self.tn) / max(total, 1)
        fg_iou = (self.tp + smooth) / (self.tp + self.fp + self.fn + smooth)
        # arka plan = TN / (TN + FP + FN)
        bg_iou = (self.tn + smooth) / (self.tn + self.fp + self.fn + smooth)
        miou = (fg_iou + bg_iou) / 2
        dice = (2 * self.tp + smooth) / (2 * self.tp + self.fp + self.fn + smooth)
        boundary = float(np.mean(self.per_image_boundary_iou)) if self.per_image_boundary_iou else 0.0

        return {
            "pixel_accuracy": pa,
            "mIoU": miou,
            "foreground_IoU": fg_iou,
            "background_IoU": bg_iou,
            "Dice": dice,
            "Boundary_IoU": boundary,
            "per_image_mIoU_mean": float(np.mean(self.per_image_iou)) if self.per_image_iou else 0.0,
            "per_image_mIoU_std": float(np.std(self.per_image_iou)) if self.per_image_iou else 0.0,
        }


def bootstrap_confidence_interval(
    values: List[float],
    n_iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple:
    """
    Bootstrap güven aralığı hesabı.

    Returns:
        (lower, upper) — %`confidence` güven aralığının alt ve üst sınırı
    """
    rng = np.random.RandomState(seed)
    values_arr = np.asarray(values)
    boots = []
    n = len(values_arr)
    for _ in range(n_iterations):
        sample = values_arr[rng.randint(0, n, size=n)]
        boots.append(sample.mean())
    lo = np.percentile(boots, (1 - confidence) / 2 * 100)
    hi = np.percentile(boots, (1 + confidence) / 2 * 100)
    return float(lo), float(hi)
