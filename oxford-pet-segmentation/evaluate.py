#!/usr/bin/env python3
"""
Test bölümünde değerlendirme betiği.

Kullanım:
    python evaluate.py --checkpoint ./results/unet/best.pth --model unet
    python evaluate.py --checkpoint ./results/deeplabv3/best.pth --model deeplabv3

Çıktılar:
    - results.json: Tüm metrikler ve %95 bootstrap güven aralıkları
    - sample_predictions/: 20 rastgele örnek için tahmin görselleri
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import OxfordIIITPetDataset
from src.metrics import SegmentationMetrics, bootstrap_confidence_interval
from src.models import build_model
from src.transforms import get_val_transform
from src.utils import get_device, get_logger, load_config, save_json, set_seed
from src.visualize import visualize_prediction


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config.yaml")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--model", type=str, required=True,
                   choices=["unet", "unet_noskip", "deeplabv3"])
    p.add_argument("--output-dir", type=str, default="./results/eval")
    p.add_argument("--num-samples", type=int, default=20,
                   help="Görselleştirilecek örnek sayısı")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    cfg = load_config(args.config)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "sample_predictions"
    samples_dir.mkdir(exist_ok=True)

    logger = get_logger("evaluate", log_file=str(out_dir / "eval.log"))
    set_seed(cfg["system"]["seed"])
    device = get_device(cfg["system"]["device"])

    # Test seti
    test_ds = OxfordIIITPetDataset(
        root_dir=cfg["data"]["data_dir"],
        split="test",
        image_size=cfg["data"]["image_size"],
        transform=get_val_transform(cfg["data"]["image_size"]),
        train_ratio=cfg["data"]["train_split"],
        val_ratio=cfg["data"]["val_split"],
        test_ratio=cfg["data"]["test_split"],
        seed=cfg["system"]["seed"],
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=False, num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
    )

    # Model
    model = build_model(args.model, cfg["models"].get(args.model, {}))
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    logger.info(f"Checkpoint yüklendi: {args.checkpoint} (epoch={ckpt.get('epoch', '?')})")

    # Değerlendirme
    metrics = SegmentationMetrics()
    sample_count = 0

    for batch_idx, (images, masks) in enumerate(tqdm(test_loader, desc="Test")):
        images = images.to(device)
        masks_dev = masks.to(device)

        out = model(images)
        if isinstance(out, dict):
            out = out["out"]

        metrics.update(out.float(), masks_dev)

        # Örnek tahminleri kaydet
        if sample_count < args.num_samples:
            preds = (torch.sigmoid(out).squeeze(1) > 0.5).cpu()
            for i in range(min(images.size(0), args.num_samples - sample_count)):
                visualize_prediction(
                    images[i].cpu(),
                    masks[i].cpu(),
                    preds[i],
                    output_path=str(samples_dir / f"sample_{sample_count:03d}.png"),
                    title=f"Test örneği #{sample_count}",
                )
                sample_count += 1

    # Sonuçlar
    results = metrics.compute()

    # Bootstrap güven aralıkları
    miou_ci = bootstrap_confidence_interval(metrics.per_image_iou)
    dice_ci = bootstrap_confidence_interval(metrics.per_image_dice)
    biou_ci = bootstrap_confidence_interval(metrics.per_image_boundary_iou)

    results_full = {
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "test_set_size": len(test_ds),
        "metrics": results,
        "confidence_intervals_95": {
            "mIoU": {"low": miou_ci[0], "high": miou_ci[1]},
            "Dice": {"low": dice_ci[0], "high": dice_ci[1]},
            "Boundary_IoU": {"low": biou_ci[0], "high": biou_ci[1]},
        },
    }

    save_json(results_full, str(out_dir / "results.json"))

    # Rapor yazdır
    logger.info("=" * 60)
    logger.info(f"Sonuçlar ({args.model}):")
    logger.info("=" * 60)
    logger.info(f"  Piksel Doğruluğu:  {results['pixel_accuracy']*100:.2f}%")
    logger.info(f"  mIoU:              {results['mIoU']*100:.2f}% "
                f"(%95 CI: [{miou_ci[0]*100:.2f}, {miou_ci[1]*100:.2f}])")
    logger.info(f"  Foreground IoU:    {results['foreground_IoU']*100:.2f}%")
    logger.info(f"  Background IoU:    {results['background_IoU']*100:.2f}%")
    logger.info(f"  Dice:              {results['Dice']*100:.2f}% "
                f"(%95 CI: [{dice_ci[0]*100:.2f}, {dice_ci[1]*100:.2f}])")
    logger.info(f"  Boundary IoU:      {results['Boundary_IoU']*100:.2f}% "
                f"(%95 CI: [{biou_ci[0]*100:.2f}, {biou_ci[1]*100:.2f}])")
    logger.info(f"  Görselleştirilen örnek: {sample_count}")
    logger.info(f"  Tüm sonuçlar: {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
