#!/bin/bash
# Tüm deneyleri sırayla çalıştırır.
# Toplam süre: GPU'da ~6 saat, CPU'da ~3 gün.

set -e

DATA_DIR="${DATA_DIR:-./data}"
RESULTS_DIR="${RESULTS_DIR:-./results}"

echo "════════════════════════════════════════════════════════════"
echo " Oxford-IIIT Pet Segmentation - Tüm Deneyler"
echo "════════════════════════════════════════════════════════════"
echo ""

# 1) Veri seti
if [ ! -d "${DATA_DIR}/images" ]; then
    echo "[ADIM 1] Veri seti indiriliyor..."
    python download_data.py --output-dir "${DATA_DIR}"
else
    echo "[ADIM 1] Veri seti zaten mevcut: ${DATA_DIR}"
fi
echo ""

# 2) Otsu temel çizgisi
echo "[ADIM 2] Otsu eşikleme temel çizgisi değerlendiriliyor..."
python otsu_baseline.py \
    --data-dir "${DATA_DIR}" \
    --output-dir "${RESULTS_DIR}/otsu"
echo ""

# 3) U-Net eğitimi
echo "[ADIM 3] U-Net eğitiliyor..."
python train.py \
    --config config.yaml \
    --model unet \
    --output-dir "${RESULTS_DIR}/unet"
echo ""

# 4) U-Net (skip-connection yok) — ablation
echo "[ADIM 4] U-Net (skip-connection yok) eğitiliyor — ablation..."
python train.py \
    --config config.yaml \
    --model unet_noskip \
    --output-dir "${RESULTS_DIR}/unet_noskip"
echo ""

# 5) DeepLabv3 eğitimi
echo "[ADIM 5] DeepLabv3 (ResNet-50) eğitiliyor..."
python train.py \
    --config config.yaml \
    --model deeplabv3 \
    --output-dir "${RESULTS_DIR}/deeplabv3"
echo ""

# 6) Test bölümünde değerlendirme
echo "[ADIM 6] Test bölümünde değerlendirme..."
python evaluate.py --checkpoint "${RESULTS_DIR}/unet/best.pth" \
    --model unet --output-dir "${RESULTS_DIR}/unet/eval"
python evaluate.py --checkpoint "${RESULTS_DIR}/unet_noskip/best.pth" \
    --model unet_noskip --output-dir "${RESULTS_DIR}/unet_noskip/eval"
python evaluate.py --checkpoint "${RESULTS_DIR}/deeplabv3/best.pth" \
    --model deeplabv3 --output-dir "${RESULTS_DIR}/deeplabv3/eval"
echo ""

echo "════════════════════════════════════════════════════════════"
echo " ✓ Tüm deneyler tamamlandı."
echo " Sonuçlar: ${RESULTS_DIR}/"
echo "════════════════════════════════════════════════════════════"
