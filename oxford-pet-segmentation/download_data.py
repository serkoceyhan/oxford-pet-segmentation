#!/usr/bin/env python3
"""
Oxford-IIIT Pet veri setini indirir ve ayıklar.

Veri seti: https://www.robots.ox.ac.uk/~vgg/data/pets/

Kullanım:
    python download_data.py --output-dir ./data
"""

import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path
from tqdm import tqdm


IMAGES_URL = "https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz"
ANNOTATIONS_URL = "https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz"


def download_with_progress(url: str, dest: Path):
    """İndirme barıyla URL'yi dest'e indirir."""
    class TqdmHook:
        def __init__(self, total_size, desc):
            self.pbar = tqdm(total=total_size, unit="B", unit_scale=True, desc=desc)

        def __call__(self, block_num, block_size, total_size):
            if self.pbar.total != total_size and total_size > 0:
                self.pbar.total = total_size
            self.pbar.update(block_size)

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response:
        total_size = int(response.headers.get("Content-Length", 0))
        hook = TqdmHook(total_size, desc=dest.name)
        with open(dest, "wb") as f:
            while True:
                chunk = response.read(8192)
                if not chunk:
                    break
                f.write(chunk)
                hook(0, len(chunk), total_size)
        hook.pbar.close()


def extract_tarball(tar_path: Path, dest_dir: Path):
    """tar.gz dosyasını dest_dir altına ayıklar."""
    print(f"Ayıklanıyor: {tar_path}")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=dest_dir)
    print(f"  → {dest_dir} dizinine ayıklandı.")


def md5sum(path: Path) -> str:
    """Dosyanın MD5 hash'ini hesaplar."""
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=str, default="./data")
    p.add_argument("--keep-tarballs", action="store_true",
                   help="Ayıklamadan sonra .tar.gz dosyalarını silme")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Oxford-IIIT Pet Veri Seti İndirici")
    print("Kaynak: Parkhi et al. (2012) — VGG, Oxford University")
    print("=" * 60)

    images_tar = out_dir / "images.tar.gz"
    annotations_tar = out_dir / "annotations.tar.gz"

    # İndir
    if not images_tar.exists():
        print(f"\n[1/2] Görüntüler indiriliyor...")
        download_with_progress(IMAGES_URL, images_tar)
    else:
        print(f"\n[1/2] Görüntüler zaten mevcut: {images_tar}")
        print(f"      MD5: {md5sum(images_tar)}")

    if not annotations_tar.exists():
        print(f"\n[2/2] Anotasyonlar indiriliyor...")
        download_with_progress(ANNOTATIONS_URL, annotations_tar)
    else:
        print(f"\n[2/2] Anotasyonlar zaten mevcut: {annotations_tar}")

    # Ayıkla
    print(f"\nAyıklama:")
    extract_tarball(images_tar, out_dir)
    extract_tarball(annotations_tar, out_dir)

    # Tarball'ları sil
    if not args.keep_tarballs:
        print(f"\nTar dosyaları siliniyor...")
        images_tar.unlink()
        annotations_tar.unlink()

    # Doğrulama
    img_count = len(list((out_dir / "images").glob("*.jpg")))
    mask_count = len(list((out_dir / "annotations" / "trimaps").glob("*.png")))

    print(f"\n{'=' * 60}")
    print(f"✓ İndirme tamamlandı.")
    print(f"  Görüntü sayısı:  {img_count}")
    print(f"  Trimap sayısı:   {mask_count}")
    print(f"  Konum:           {out_dir.resolve()}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
