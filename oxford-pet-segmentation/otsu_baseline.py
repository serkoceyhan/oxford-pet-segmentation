#!/usr/bin/env python3
"""
Otsu eşikleme temel çizgisi (baseline) — Otsu (1979).

Eğitim gerektirmeden, test seti üzerindeki performansı doğrudan değerlendirir.
Bu betik tezdeki "klasik yaklaşım" karşılaştırmasının kaynak kodudur.

Kullanım:
    python otsu_baseline.py --data-dir ./data --output-dir ./results/otsu
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.dataset import OxfordIIITPetDataset
from src.metrics import SegmentationMetrics, bootstrap_confidence_interval
from src.utils import get_logger, save_json


def otsu_segment(rgb_image: np.ndarray) -> np.ndarray:
    """
    Bir RGB görüntü üzerinde Otsu eşikleme uygular.

    Strateji:
        1. Görüntüyü gri tonlamaya çevir.
        2. Hafif Gaussian smoothing uygula (gürültü azaltma).
        3. Otsu yöntemiyle iki sınıf arası varyansı maksimize eden eşiği bul.
        4. Hayvan genelde arka plandan daha koyu/karanlıktır varsayımıyla,
           daha küçük popülasyonlu sınıfı ön plan olarak seç.

    Args:
        rgb_image: RGB görüntü, uint8 [H, W, 3]

    Returns:
        İkili maske [H, W], 0/1
    """
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu eşiği bul
    _, binary = cv2.threshold(gray, 0, 1,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ön plan/arka plan kararı: daha küçük popülasyon ön plan kabul edilir
    if binary.sum() > binary.size / 2:
        binary = 1 - binary

    # Hafif morfolojik temizleme (delik kapatma)
    kernel = np.ones((3, 3), dtype=np.uint8)
    binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    return binary.astype(np.uint8)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--save-samples", type=int, default=20,
                   help="Kaç görsel örneği kaydet")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "sample_predictions"
    samples_dir.mkdir(exist_ok=True)

    logger = get_logger("otsu", log_file=str(out_dir / "otsu.log"))
    logger.info("Otsu eşikleme temel çizgisi değerlendirmesi başlıyor...")

    # Test seti (augmentation YOK; sadece resize)
    test_ds = OxfordIIITPetDataset(
        root_dir=args.data_dir,
        split="test",
        image_size=args.image_size,
        transform=None,  # Raw görüntü kullanacağız
        seed=42,
    )

    metrics = SegmentationMetrics()
    sample_count = 0

    import torch
    for idx in tqdm(range(len(test_ds)), desc="Otsu"):
        # Ham görüntüyü yeniden yükle (transform=None olduğu için
        # dataset zaten tensor olarak verir; biz numpy istiyoruz)
        img_path, mask_path = test_ds.files[idx]
        rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (args.image_size, args.image_size))

        # Maske
        gt = np.array(Image.open(mask_path))
        gt = cv2.resize(gt, (args.image_size, args.image_size),
                          interpolation=cv2.INTER_NEAREST)
        gt_binary = np.zeros_like(gt, dtype=np.uint8)
        gt_binary[(gt == 1) | (gt == 3)] = 1

        # Otsu tahmin
        pred = otsu_segment(rgb)

        # Metriklere ekle (SegmentationMetrics, tensor bekler)
        logits = torch.from_numpy(pred.astype(np.float32) * 10 - 5)[None, None]
        target = torch.from_numpy(gt_binary)[None]
        metrics.update(logits, target)

        # Örnek görsel kaydet
        if sample_count < args.save_samples:
            from src.visualize import overlay_mask
            overlay = overlay_mask(rgb, pred, color=(255, 0, 0))
            cv2.imwrite(str(samples_dir / f"otsu_sample_{sample_count:03d}.png"),
                          cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            sample_count += 1

    # Sonuçlar
    results = metrics.compute()
    miou_ci = bootstrap_confidence_interval(metrics.per_image_iou)
    dice_ci = bootstrap_confidence_interval(metrics.per_image_dice)
    biou_ci = bootstrap_confidence_interval(metrics.per_image_boundary_iou)

    results_full = {
        "method": "Otsu Thresholding (Otsu, 1979)",
        "test_set_size": len(test_ds),
        "image_size": args.image_size,
        "metrics": results,
        "confidence_intervals_95": {
            "mIoU": {"low": miou_ci[0], "high": miou_ci[1]},
            "Dice": {"low": dice_ci[0], "high": dice_ci[1]},
            "Boundary_IoU": {"low": biou_ci[0], "high": biou_ci[1]},
        },
    }
    save_json(results_full, str(out_dir / "results.json"))

    logger.info("=" * 60)
    logger.info("Otsu Eşikleme Sonuçları:")
    logger.info("=" * 60)
    logger.info(f"  Piksel Doğruluğu:  {results['pixel_accuracy']*100:.2f}%")
    logger.info(f"  mIoU:              {results['mIoU']*100:.2f}% "
                f"(%95 CI: [{miou_ci[0]*100:.2f}, {miou_ci[1]*100:.2f}])")
    logger.info(f"  Dice:              {results['Dice']*100:.2f}% "
                f"(%95 CI: [{dice_ci[0]*100:.2f}, {dice_ci[1]*100:.2f}])")
    logger.info(f"  Boundary IoU:      {results['Boundary_IoU']*100:.2f}% "
                f"(%95 CI: [{biou_ci[0]*100:.2f}, {biou_ci[1]*100:.2f}])")


if __name__ == "__main__":
    main()
