#!/usr/bin/env python3
"""
Tek görüntü üzerinde tahmin betiği.

Kullanım:
    python predict.py --image kedim.jpg --checkpoint ./results/unet/best.pth --model unet
    python predict.py --image kopegim.png --checkpoint ./results/deeplabv3/best.pth --model deeplabv3
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.models import build_model
from src.transforms import get_val_transform, IMAGENET_MEAN, IMAGENET_STD
from src.utils import get_device, load_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config.yaml")
    p.add_argument("--image", type=str, required=True, help="Girdi görüntü yolu")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--model", type=str, required=True,
                   choices=["unet", "unet_noskip", "deeplabv3"])
    p.add_argument("--output", type=str, default="prediction.png")
    p.add_argument("--threshold", type=float, default=0.5)
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg["system"]["device"])

    # Görüntüyü yükle
    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"Görüntü bulunamadı: {img_path}")

    image_bgr = cv2.imread(str(img_path))
    if image_bgr is None:
        raise ValueError(f"Görüntü okunamadı: {img_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    original_h, original_w = image_rgb.shape[:2]

    # Ön işleme
    image_size = cfg["data"]["image_size"]
    transform = get_val_transform(image_size)
    transformed = transform(image=image_rgb, mask=np.zeros_like(image_rgb[:, :, 0]))
    img_tensor = transformed["image"].unsqueeze(0).to(device)

    # Model
    model = build_model(args.model, cfg["models"].get(args.model, {}))
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    # Çıkarım
    out = model(img_tensor)
    if isinstance(out, dict):
        out = out["out"]
    prob = torch.sigmoid(out).squeeze().cpu().numpy()

    # Orijinal boyuta geri ölçekle
    prob_resized = cv2.resize(prob, (original_w, original_h),
                                  interpolation=cv2.INTER_LINEAR)
    mask = (prob_resized > args.threshold).astype(np.uint8)

    # Görselleştirme
    overlay = image_rgb.copy().astype(np.float32)
    overlay[mask == 1] = 0.5 * overlay[mask == 1] + 0.5 * np.array([255, 0, 0])
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # Yan yana göster
    combined = np.hstack([
        image_rgb,
        np.stack([mask * 255] * 3, axis=-1).astype(np.uint8),
        overlay,
    ])

    out_path = Path(args.output)
    cv2.imwrite(str(out_path), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))

    # İstatistikler
    fg_ratio = mask.sum() / mask.size
    print(f"✓ Tahmin tamamlandı: {out_path}")
    print(f"  Model: {args.model}")
    print(f"  Görüntü boyutu: {original_w}×{original_h}")
    print(f"  Ön plan oranı: {fg_ratio*100:.2f}%")
    print(f"  Ortalama güven: {prob_resized[mask == 1].mean()*100:.2f}%" if mask.sum() > 0 else "  Ön plan tespit edilmedi.")


if __name__ == "__main__":
    main()
