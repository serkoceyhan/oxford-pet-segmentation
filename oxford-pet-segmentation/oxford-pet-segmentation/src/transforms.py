"""
Veri artırma (augmentation) tanımları.
Albumentations kütüphanesi kullanılmıştır (Buslaev ve diğerleri, 2020).
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

# ImageNet normalizasyon istatistikleri (ResNet-50 omurgası ImageNet'te
# önceden eğitildiği için transfer öğrenmeden tam yararlanmak adına bu
# değerler kullanılmıştır)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(image_size: int = 256, cfg: dict = None):
    """
    Eğitim seti için augmentation pipeline.

    Args:
        image_size: Hedef çözünürlük (kare).
        cfg: Augmentation parametrelerini içeren sözlük.
             None ise varsayılan değerler kullanılır.

    Returns:
        albumentations.Compose nesnesi
    """
    if cfg is None:
        cfg = {
            "horizontal_flip": 0.50,
            "rotation_limit": 15,
            "brightness_limit": 0.20,
            "contrast_limit": 0.20,
            "gauss_blur": 0.20,
            "elastic_transform": 0.20,
            "random_crop": 0.30,
        }

    return A.Compose([
        A.Resize(height=image_size, width=image_size),

        # Geometrik dönüşümler
        A.HorizontalFlip(p=cfg["horizontal_flip"]),
        A.Rotate(limit=cfg["rotation_limit"], p=0.50),

        # Renk/intensite dönüşümleri
        A.RandomBrightnessContrast(
            brightness_limit=cfg["brightness_limit"],
            contrast_limit=cfg["contrast_limit"],
            p=0.30,
        ),

        # Bulanıklık
        A.GaussianBlur(blur_limit=(3, 5), p=cfg["gauss_blur"]),

        # Elastik deformasyon (U-Net orijinal yayınından ilhamla)
        A.ElasticTransform(alpha=1, sigma=50, p=cfg["elastic_transform"]),

        # Crop + resize
        A.OneOf([
            A.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(0.75, 1.0),
                ratio=(0.85, 1.15),
            ),
            A.NoOp(),
        ], p=cfg["random_crop"]),

        # Normalizasyon ve tensöre çevirme
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transform(image_size: int = 256):
    """Doğrulama ve test setleri için augmentation YOK; sadece resize."""
    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def denormalize(tensor):
    """Normalizasyonu geri al (görselleştirme için)."""
    import torch
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return tensor * std + mean
