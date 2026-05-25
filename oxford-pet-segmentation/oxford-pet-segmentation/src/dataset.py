"""
Oxford-IIIT Pet Veri Seti için PyTorch Dataset sınıfı.

Veri seti: Parkhi et al. (2012). "Cats and dogs". CVPR 2012.
"""

import os
import random
from pathlib import Path
from typing import Optional, Tuple, Callable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class OxfordIIITPetDataset(Dataset):
    """
    Oxford-IIIT Pet veri setini ikili (binary) segmentasyon için yükler.

    Trimap maskesinde:
        1 = ön plan (hayvan)
        2 = arka plan
        3 = belirsiz sınır bölgesi

    Bu çalışmada sınır bölgesi (3) ön plana dahil edilmiş (1 ile birleştirilmiş)
    ve ikili maske olarak kullanılmıştır.

    Args:
        root_dir: Veri setinin kök dizini. Şu alt klasörleri içermeli:
                  - images/      (.jpg dosyaları)
                  - annotations/trimaps/  (.png dosyaları)
        split: 'train' | 'val' | 'test'
        image_size: Yeniden boyutlandırma hedefi (kare; örn. 256)
        transform: Albumentations transform (görüntü + maske eş zamanlı)
        train_ratio: Eğitim oranı (varsayılan 0.70)
        val_ratio: Doğrulama oranı (varsayılan 0.15)
        test_ratio: Test oranı (varsayılan 0.15)
        seed: Bölmeleme için rastgele tohum (üreyebilirlik)
    """

    IMAGE_DIR = "images"
    MASK_DIR = "annotations/trimaps"

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        image_size: int = 256,
        transform: Optional[Callable] = None,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ):
        assert split in ["train", "val", "test"], f"Geçersiz split: {split}"
        assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, \
            "Bölmelerin toplamı 1 olmalı"

        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size
        self.transform = transform

        # Görüntü dosyalarını topla
        image_dir = self.root_dir / self.IMAGE_DIR
        all_images = sorted(image_dir.glob("*.jpg"))

        # Trimap karşılığı olmayanları filtrele
        mask_dir = self.root_dir / self.MASK_DIR
        valid_pairs = []
        for img_path in all_images:
            mask_path = mask_dir / (img_path.stem + ".png")
            if mask_path.exists():
                valid_pairs.append((img_path, mask_path))

        # Irk bazında tabakalandırılmış bölmeleme
        breed_to_files = {}
        for img_path, mask_path in valid_pairs:
            # Dosya adı: <breed_name>_<num>.jpg
            breed = "_".join(img_path.stem.split("_")[:-1])
            breed_to_files.setdefault(breed, []).append((img_path, mask_path))

        rng = random.Random(seed)
        train_files, val_files, test_files = [], [], []
        for breed, files in breed_to_files.items():
            rng.shuffle(files)
            n = len(files)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            train_files.extend(files[:n_train])
            val_files.extend(files[n_train:n_train + n_val])
            test_files.extend(files[n_train + n_val:])

        # İlgili split'i seç
        split_map = {"train": train_files, "val": val_files, "test": test_files}
        self.files = split_map[split]

        print(f"[Dataset] {split.upper()}: {len(self.files)} örnek yüklendi.")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.files[idx]

        # Görüntüyü yükle (RGB)
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Maskeyi yükle (trimap)
        mask = np.array(Image.open(mask_path))

        # Trimap'i ikili maskeye dönüştür:
        # 1 (ön plan) ve 3 (belirsiz sınır) → 1
        # 2 (arka plan) → 0
        binary_mask = np.zeros_like(mask, dtype=np.uint8)
        binary_mask[(mask == 1) | (mask == 3)] = 1

        # Augmentation
        if self.transform is not None:
            transformed = self.transform(image=image, mask=binary_mask)
            image = transformed["image"]
            mask = transformed["mask"]
        else:
            # Hiç transform yoksa basit resize
            image = cv2.resize(image, (self.image_size, self.image_size))
            mask = cv2.resize(binary_mask, (self.image_size, self.image_size),
                              interpolation=cv2.INTER_NEAREST)
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask).float()

        # Maskenin shape'i [H, W] olsun (kanal ekseni yok)
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask.squeeze(0)
        mask = mask.float()

        return image, mask

    def get_breed(self, idx: int) -> str:
        """Bir örneğin ırk adını döndürür (hata analizinde işe yarar)."""
        img_path, _ = self.files[idx]
        return "_".join(img_path.stem.split("_")[:-1])
