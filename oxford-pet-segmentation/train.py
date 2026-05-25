#!/usr/bin/env python3
"""
Eğitim betiği — U-Net veya DeepLabv3'ü Oxford-IIIT Pet üzerinde eğitir.

Kullanım:
    python train.py --config config.yaml --model unet --output-dir ./results/unet
    python train.py --config config.yaml --model deeplabv3 --output-dir ./results/deeplabv3

Çıktılar:
    output_dir/
        best.pth        # En iyi doğrulama mIoU'suna sahip ağırlıklar
        last.pth        # Son epoch ağırlıkları
        history.json    # Eğitim/doğrulama eğrileri
        curves.png      # Görselleştirilmiş eğriler
        config_used.yaml # Çalışmada kullanılan tam konfigürasyon
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import OxfordIIITPetDataset
from src.losses import build_loss
from src.metrics import SegmentationMetrics
from src.models import build_model, count_parameters
from src.transforms import get_train_transform, get_val_transform
from src.utils import (
    get_device,
    get_logger,
    load_config,
    save_json,
    set_seed,
    format_number,
)
from src.visualize import plot_training_curves


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config.yaml")
    p.add_argument("--model", type=str, required=True,
                   choices=["unet", "unet_noskip", "deeplabv3"])
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--resume", type=str, default=None,
                   help="Önceki checkpoint'ten devam et")
    return p.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    use_amp: bool, logger, epoch: int):
    """Bir epoch eğitim çevrimi."""
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Eğitim]", leave=False)

    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                       enabled=use_amp):
            out = model(images)
            # torchvision DeepLab dict döndürür
            if isinstance(out, dict):
                out = out["out"]
            loss = criterion(out, masks)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, device, use_amp: bool, epoch: int):
    """Doğrulama çevrimi."""
    model.eval()
    total_loss = 0.0
    metrics = SegmentationMetrics()
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Doğrulama]", leave=False)

    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                       enabled=use_amp):
            out = model(images)
            if isinstance(out, dict):
                out = out["out"]
            loss = criterion(out, masks)

        total_loss += loss.item()
        metrics.update(out.float(), masks)

    results = metrics.compute()
    return total_loss / len(loader), results


def main():
    args = parse_args()
    cfg = load_config(args.config)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Logger
    logger = get_logger("train", log_file=str(out_dir / "train.log"))
    logger.info(f"Konfigürasyon yüklendi: {args.config}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Çıktı dizini: {out_dir}")

    # Üretebilirlik
    set_seed(cfg["system"]["seed"])

    # Cihaz
    device = get_device(cfg["system"]["device"])
    logger.info(f"Cihaz: {device}")

    # Veri setleri
    image_size = cfg["data"]["image_size"]
    train_tf = get_train_transform(image_size, cfg["augmentation"])
    val_tf = get_val_transform(image_size)

    train_ds = OxfordIIITPetDataset(
        root_dir=cfg["data"]["data_dir"],
        split="train",
        image_size=image_size,
        transform=train_tf,
        train_ratio=cfg["data"]["train_split"],
        val_ratio=cfg["data"]["val_split"],
        test_ratio=cfg["data"]["test_split"],
        seed=cfg["system"]["seed"],
    )
    val_ds = OxfordIIITPetDataset(
        root_dir=cfg["data"]["data_dir"],
        split="val",
        image_size=image_size,
        transform=val_tf,
        train_ratio=cfg["data"]["train_split"],
        val_ratio=cfg["data"]["val_split"],
        test_ratio=cfg["data"]["test_split"],
        seed=cfg["system"]["seed"],
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=True, num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"], drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=False, num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
    )

    # Model
    model = build_model(args.model, cfg["models"].get(args.model, {}))
    model = model.to(device)
    n_params = count_parameters(model)
    logger.info(f"Model parametre sayısı: {format_number(n_params)}")

    # Optimizer ve scheduler
    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        betas=(cfg["optimizer"]["beta1"], cfg["optimizer"]["beta2"]),
        eps=cfg["optimizer"]["eps"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["num_epochs"], eta_min=1e-7,
    )

    # Kayıp
    criterion = build_loss(cfg["loss"]).to(device)

    # AMP
    use_amp = cfg["training"]["mixed_precision"] and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    # Resume?
    start_epoch = 1
    best_miou = 0.0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_miou = ckpt.get("best_miou", 0.0)
        logger.info(f"Checkpoint'ten devam ediliyor: epoch {start_epoch}")

    # Eğitim döngüsü
    history = {"train_loss": [], "val_loss": [], "val_miou": [], "lr": []}

    for epoch in range(start_epoch, cfg["training"]["num_epochs"] + 1):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer,
                                       scaler, device, use_amp, logger, epoch)
        val_loss, val_results = validate(model, val_loader, criterion, device,
                                            use_amp, epoch)
        scheduler.step()

        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_miou"].append(val_results["mIoU"])
        history["lr"].append(optimizer.param_groups[0]["lr"])

        logger.info(
            f"Epoch {epoch:03d}/{cfg['training']['num_epochs']:03d} "
            f"| Eğitim kaybı: {train_loss:.4f} "
            f"| Doğrulama kaybı: {val_loss:.4f} "
            f"| mIoU: {val_results['mIoU']*100:.2f}% "
            f"| Dice: {val_results['Dice']*100:.2f}% "
            f"| LR: {optimizer.param_groups[0]['lr']:.2e} "
            f"| Süre: {elapsed:.1f}s"
        )

        # En iyi modeli kaydet
        if val_results["mIoU"] > best_miou:
            best_miou = val_results["mIoU"]
            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_miou": best_miou,
                "metrics": val_results,
                "model_name": args.model,
            }
            torch.save(ckpt, out_dir / "best.pth")
            logger.info(f"  ✓ Yeni en iyi mIoU: {best_miou*100:.2f}% → kaydedildi.")

        # Her zaman son durumu da kaydet
        torch.save({"model": model.state_dict(), "epoch": epoch}, out_dir / "last.pth")

    # Final
    save_json(history, str(out_dir / "history.json"))
    plot_training_curves(
        history["train_loss"],
        history["val_loss"],
        history["val_miou"],
        output_path=str(out_dir / "curves.png"),
    )

    # Konfigürasyonu da yaz
    import yaml
    with open(out_dir / "config_used.yaml", "w") as f:
        yaml.dump(cfg, f, allow_unicode=True)

    logger.info(f"Eğitim tamamlandı. En iyi doğrulama mIoU: {best_miou*100:.2f}%")


if __name__ == "__main__":
    main()
