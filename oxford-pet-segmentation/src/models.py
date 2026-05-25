"""
Segmentasyon modelleri.

İçerikler:
    - UNet: Ronneberger ve arkadaşları (2015) tarafından önerilen orijinal mimari.
    - get_deeplabv3: torchvision'ın ResNet-50 omurgalı DeepLabv3 modelinin
      ikili segmentasyon için uyarlanmış sürümü.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.segmentation as tv_seg


# ============================================================================
# U-Net (Ronneberger et al., 2015)
# ============================================================================
class DoubleConv(nn.Module):
    """U-Net'in temel yapı bloğu: Conv → BN → ReLU → Conv → BN → ReLU"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """Downsampling: MaxPool → DoubleConv"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.layers(x)


class Up(nn.Module):
    """Upsampling + skip-connection birleştirme + DoubleConv"""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = False):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            # Transposed convolution (orijinal U-Net'teki gibi)
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2,
                                          kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x_dec, x_enc):
        x_dec = self.up(x_dec)
        # Eğer boyutlar tam eşleşmiyorsa pad/crop
        diff_y = x_enc.size(2) - x_dec.size(2)
        diff_x = x_enc.size(3) - x_dec.size(3)
        x_dec = F.pad(x_dec, [diff_x // 2, diff_x - diff_x // 2,
                              diff_y // 2, diff_y - diff_y // 2])
        # Skip-connection: kanal eksenli birleştirme
        x = torch.cat([x_enc, x_dec], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net mimarisi (Ronneberger et al., 2015).

    Args:
        in_channels: Girdi kanal sayısı (RGB için 3).
        out_channels: Çıktı kanal sayısı (ikili segmentasyon için 1).
        base_filters: İlk katmandaki filtre sayısı (orijinal yayında 64).
        bilinear: True ise bilinear upsampling, False ise transposed conv.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_filters: int = 64,
        bilinear: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        f = base_filters

        # Encoder
        self.inc = DoubleConv(in_channels, f)
        self.down1 = Down(f, f * 2)
        self.down2 = Down(f * 2, f * 4)
        self.down3 = Down(f * 4, f * 8)
        self.down4 = Down(f * 8, f * 16)

        # Decoder
        self.up1 = Up(f * 16, f * 8, bilinear)
        self.up2 = Up(f * 8, f * 4, bilinear)
        self.up3 = Up(f * 4, f * 2, bilinear)
        self.up4 = Up(f * 2, f, bilinear)

        # Çıkış 1×1 evrişimi
        self.outc = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder yolu
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder yolu (skip-connection'lar ile)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Çıkış
        return self.outc(x)


class UNetNoSkip(UNet):
    """
    U-Net'in skip-connection'sız varyantı (4.2'deki kontrol deneyi için).
    Encoder çıktıları decoder'a iletilmez; yalnızca bottleneck'ten upsampling
    yapılır.
    """

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder — skip-connection yok, zero-tensor pas geç
        zero1 = torch.zeros_like(x4)
        zero2 = torch.zeros_like(x3)
        zero3 = torch.zeros_like(x2)
        zero4 = torch.zeros_like(x1)

        x = self.up1(x5, zero1)
        x = self.up2(x, zero2)
        x = self.up3(x, zero3)
        x = self.up4(x, zero4)

        return self.outc(x)


# ============================================================================
# DeepLabv3 (Chen et al., 2017) — torchvision wrapper
# ============================================================================
def get_deeplabv3(
    num_classes: int = 1,
    pretrained_backbone: bool = True,
    aux_loss: bool = False,
) -> nn.Module:
    """
    torchvision'ın ResNet-50 omurgalı DeepLabv3 modelini yükler ve son
    sınıflandırıcı katmanını ikili segmentasyon için yeniden tanımlar.

    Args:
        num_classes: Çıkış kanal sayısı (ikili için 1 → sigmoid kullanılacak).
        pretrained_backbone: ImageNet üzerinde önceden eğitilmiş ağırlıkları
                             kullan.
        aux_loss: Yardımcı kayıp kafasını kullan (varsayılan: kapalı).
    """
    weights_backbone = "DEFAULT" if pretrained_backbone else None

    model = tv_seg.deeplabv3_resnet50(
        weights=None,
        weights_backbone=weights_backbone,
        num_classes=21,            # Varsayılan: Pascal VOC (21 sınıf)
        aux_loss=aux_loss,
    )

    # Son sınıflandırıcıyı ikili segmentasyona göre yeniden tanımla
    in_channels = model.classifier[-1].in_channels
    model.classifier[-1] = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    if aux_loss and model.aux_classifier is not None:
        in_channels_aux = model.aux_classifier[-1].in_channels
        model.aux_classifier[-1] = nn.Conv2d(in_channels_aux, num_classes, kernel_size=1)

    return model


# ============================================================================
# Fabrika fonksiyonu
# ============================================================================
def build_model(name: str, cfg: dict) -> nn.Module:
    """
    Konfigürasyondan model üretir.

    Args:
        name: 'unet' | 'unet_noskip' | 'deeplabv3'
        cfg: Modele özgü konfigürasyon sözlüğü.
    """
    name = name.lower()
    if name == "unet":
        return UNet(
            in_channels=cfg.get("in_channels", 3),
            out_channels=cfg.get("out_channels", 1),
            base_filters=cfg.get("base_filters", 64),
            bilinear=cfg.get("bilinear_upsampling", False),
        )
    if name == "unet_noskip":
        return UNetNoSkip(
            in_channels=cfg.get("in_channels", 3),
            out_channels=cfg.get("out_channels", 1),
            base_filters=cfg.get("base_filters", 64),
        )
    if name == "deeplabv3":
        return get_deeplabv3(
            num_classes=cfg.get("num_classes", 1),
            pretrained_backbone=cfg.get("pretrained", True),
            aux_loss=cfg.get("aux_loss", False),
        )
    raise ValueError(f"Bilinmeyen model: {name}")


def count_parameters(model: nn.Module) -> int:
    """Eğitilebilir parametre sayısını döndürür."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
