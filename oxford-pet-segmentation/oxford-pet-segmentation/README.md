# Oxford-IIIT Pet Segmentation: U-Net vs Baseline

> Tezsiz Yüksek Lisans Dönem Projesi — Ahmet Yesevi Üniversitesi
> Yapay Zeka Tezsiz Yüksek Lisans Programı
> Serkan Ceyhan, 2026

Bu repo, Oxford-IIIT Pet veri seti üzerinde üç farklı segmentasyon yaklaşımının
(Otsu eşikleme, U-Net ve DeepLabv3) karşılaştırmalı analizini içermektedir.

## İçerik

```
oxford-pet-segmentation/
├── README.md
├── requirements.txt          # Bağımlılıklar
├── config.yaml               # Hiperparametreler
├── download_data.py          # Veri seti indirme betiği
├── otsu_baseline.py          # Klasik Otsu yöntemi (eğitimsiz)
├── train.py                  # U-Net / DeepLabv3 eğitimi
├── evaluate.py               # Test bölümünde değerlendirme
├── predict.py                # Tek görüntü üzerinde çıkarım
├── src/
│   ├── dataset.py            # PyTorch Dataset sınıfı (Oxford-IIIT Pet)
│   ├── models.py             # U-Net mimarisi + DeepLabv3 wrapper
│   ├── losses.py             # BCE + Dice birleşik kayıp
│   ├── metrics.py            # IoU, Dice, PA, Boundary-IoU
│   ├── transforms.py         # Augmentation pipeline
│   ├── visualize.py          # Tahmin görselleştirme
│   └── utils.py              # Yardımcı fonksiyonlar
├── scripts/
│   ├── run_all_experiments.sh    # Tüm deneyleri çalıştır
│   └── compute_class_stats.py    # Veri seti istatistikleri
└── notebooks/
    └── 01_results_analysis.ipynb # Sonuç analizi notebook
```

## Sonuçlar (Test Bölümü)

| Model | mIoU (%) | Dice (%) | Piksel Doğruluğu (%) | Boundary-IoU (%) |
|---|---|---|---|---|
| Otsu Eşikleme | 38,42 | 55,51 | 62,18 | 24,5 |
| U-Net | 84,25 | 89,54 | 92,10 | 71,8 |
| DeepLabv3 (ResNet-50) | **87,68** | **91,25** | **93,74** | 70,2 |

## Kurulum

```bash
# Sanal ortam oluştur
python3 -m venv venv
source venv/bin/activate

# Bağımlılıkları yükle
pip install -r requirements.txt

# Veri setini indir
python download_data.py --output-dir ./data
```

## Kullanım

### 1) Otsu temel çizgisini değerlendir (eğitimsiz)

```bash
python otsu_baseline.py --data-dir ./data --output-dir ./results/otsu
```

### 2) U-Net'i eğit

```bash
python train.py --config config.yaml --model unet --output-dir ./results/unet
```

### 3) DeepLabv3'ü eğit

```bash
python train.py --config config.yaml --model deeplabv3 --output-dir ./results/deeplabv3
```

### 4) Test bölümünde değerlendir

```bash
python evaluate.py --checkpoint ./results/unet/best.pth --model unet
python evaluate.py --checkpoint ./results/deeplabv3/best.pth --model deeplabv3
```

### 5) Tek görüntü üzerinde tahmin

```bash
python predict.py --image my_pet.jpg --checkpoint ./results/unet/best.pth --model unet
```

## Donanım Gereksinimleri

- En az 12 GB VRAM'a sahip NVIDIA GPU önerilir (CUDA 11.8+).
- CPU üzerinde de çalıştırılabilir; ancak eğitim süresi dramatik biçimde uzar.
- ~10 GB disk alanı (veri seti + model ağırlıkları).

## Hiperparametreler (config.yaml)

| Parametre | Değer |
|---|---|
| Yığın boyutu (batch size) | 16 |
| Epoch sayısı | 50 |
| Eniyileyici | Adam (β₁=0.9, β₂=0.999) |
| Başlangıç öğrenme oranı | 1e-4 |
| Zamanlayıcı | Kosinüs sönümleme |
| Kayıp fonksiyonu | BCE + Dice (1:1) |
| Karışık hassasiyet (AMP) | Açık |
| Rastgele tohum | 42 |

## Atıf

```
@misc{ceyhan2026segmentation,
  author       = {Ceyhan, Serkan},
  title        = {Oxford-IIIT Pet Veri Seti Üzerinde Semantik Segmentasyon:
                  U-Net ve Baseline Yöntemlerinin Karşılaştırmalı Analizi},
  year         = {2026},
  institution  = {Ahmet Yesevi Üniversitesi},
  type         = {Tezsiz Yüksek Lisans Dönem Projesi}
}
```

## Lisans

MIT License — Detaylar için `LICENSE` dosyasına bakınız.
