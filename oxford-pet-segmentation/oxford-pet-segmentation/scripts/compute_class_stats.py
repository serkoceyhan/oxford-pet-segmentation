#!/usr/bin/env python3
"""
Veri seti istatistiklerini hesaplar ve rapor olarak çıkarır.

Üretilen rapor:
    - Toplam görüntü sayısı
    - Irk başına görüntü sayısı
    - Görüntü çözünürlüğü dağılımı
    - Ön plan/arka plan piksel oranı

Kullanım:
    python scripts/compute_class_stats.py --data-dir ./data --output stats.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--output", type=str, default="dataset_stats.json")
    return p.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    images_dir = data_dir / "images"
    masks_dir = data_dir / "annotations" / "trimaps"

    if not images_dir.exists():
        raise FileNotFoundError(f"images/ klasörü bulunamadı: {images_dir}")

    breed_count = defaultdict(int)
    widths, heights = [], []
    fg_ratios = []

    image_files = sorted(images_dir.glob("*.jpg"))
    print(f"Analiz ediliyor: {len(image_files)} görüntü")

    for img_path in tqdm(image_files):
        # Irk adı
        breed = "_".join(img_path.stem.split("_")[:-1])
        breed_count[breed] += 1

        # Çözünürlük
        with Image.open(img_path) as img:
            w, h = img.size
            widths.append(w)
            heights.append(h)

        # Ön plan oranı (trimap'ten)
        mask_path = masks_dir / (img_path.stem + ".png")
        if mask_path.exists():
            mask = np.array(Image.open(mask_path))
            fg = ((mask == 1) | (mask == 3)).sum()
            total = mask.size
            fg_ratios.append(fg / total)

    # Rapor
    stats = {
        "total_images": len(image_files),
        "total_breeds": len(breed_count),
        "breeds": dict(sorted(breed_count.items())),
        "resolution": {
            "width_min": int(min(widths)),
            "width_max": int(max(widths)),
            "width_mean": float(np.mean(widths)),
            "width_median": float(np.median(widths)),
            "height_min": int(min(heights)),
            "height_max": int(max(heights)),
            "height_mean": float(np.mean(heights)),
            "height_median": float(np.median(heights)),
        },
        "foreground_ratio": {
            "mean": float(np.mean(fg_ratios)),
            "std": float(np.std(fg_ratios)),
            "median": float(np.median(fg_ratios)),
            "min": float(np.min(fg_ratios)),
            "max": float(np.max(fg_ratios)),
        },
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Veri Seti İstatistikleri")
    print(f"{'='*60}")
    print(f"Toplam görüntü:   {stats['total_images']}")
    print(f"Irk sayısı:        {stats['total_breeds']}")
    print(f"Çözünürlük (W):    {stats['resolution']['width_min']}-{stats['resolution']['width_max']} "
          f"(medyan {stats['resolution']['width_median']:.0f})")
    print(f"Çözünürlük (H):    {stats['resolution']['height_min']}-{stats['resolution']['height_max']} "
          f"(medyan {stats['resolution']['height_median']:.0f})")
    print(f"Ön plan oranı:     {stats['foreground_ratio']['mean']*100:.2f}% ± "
          f"{stats['foreground_ratio']['std']*100:.2f}%")
    print(f"\nDetaylı rapor: {args.output}")


if __name__ == "__main__":
    main()
