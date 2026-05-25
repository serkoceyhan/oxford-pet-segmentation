"""
Yardımcı fonksiyonlar: tohum sabitleme, konfigürasyon yükleme, logger.
"""

import json
import logging
import random
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    """Tüm RNG'leri sabitler (üretebilirlik için)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministik davranış (yavaşlık pahasına)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_config(path: str) -> Dict[str, Any]:
    """YAML konfigürasyon dosyasını yükler."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: dict, path: str) -> None:
    """JSON olarak kaydeder (Türkçe karakter destekli)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_logger(name: str = "segmentation", log_file: str = None) -> logging.Logger:
    """Konsola ve isteğe bağlı dosyaya yazan bir logger üretir."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                             datefmt="%Y-%m-%d %H:%M:%S")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def get_device(preferred: str = "cuda") -> torch.device:
    """Kullanılabilir en iyi cihazı seçer."""
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if preferred == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Eğitilebilir parametre sayısını döndürür."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_number(n: int) -> str:
    """Sayıları binlik ayraçla okunaklı hale getirir: 31337852 → '31.337.852'"""
    return f"{n:,}".replace(",", ".")
