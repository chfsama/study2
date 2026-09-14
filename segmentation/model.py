"""
Brain Tumor Segmentation Models
U-Net variants for BRISC 2025 dataset segmentation task
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# =============================================================================
# Base building blocks
# =============================================================================

class DoubleConv(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        mid_channels = mid_channels or out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2,
                                         kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Handle size mismatch due to odd dimensions
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Final 1x1 convolution to produce output channels"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# =============================================================================
# Attention Gate (for Attention U-Net)
# =============================================================================

class AttentionGate(nn.Module):
    """Attention Gate for skip connections"""

    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


# =============================================================================
# Nested conv block (for U-Net++)
# =============================================================================

class NestedConvBlock(nn.Module):
    """A building block used in U-Net++ dense connections"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        return self.conv(x)


# =============================================================================
# 1. U-Net
# =============================================================================

class UNet(nn.Module):
    """
    U-Net: Convolutional Networks for Biomedical Image Segmentation

    Reference:
        Ronneberger, Fischer & Brox (2015) U-Net: Convolutional Networks
        for Biomedical Image Segmentation. MICCAI.
        https://arxiv.org/abs/1505.04597
    """

    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512, 1024],
                 bilinear=True, deep_supervision=False):
        """
        Args:
            in_channels: Number of input channels (3 for RGB)
            out_channels: Number of output channels (1 for binary segmentation)
            features: List of feature dimensions at each level
            bilinear: Use bilinear upsampling (vs transposed conv)
            deep_supervision: 在 decoder 中间层挂辅助分割头（加速浅层收敛，
                              50 轮训练接近原 80 轮效果）；forward 返回 list，
                              末尾为主输出（train.py 深监督分支已兼容）
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.deep_supervision = deep_supervision

        # Encoder
        self.inc = DoubleConv(in_channels, features[0])
        self.down1 = Down(features[0], features[1])
        self.down2 = Down(features[1], features[2])
        self.down3 = Down(features[2], features[3])
        factor = 2 if bilinear else 1
        self.down4 = Down(features[3], features[4] // factor)

        # Decoder
        self.up1 = Up(features[4], features[3] // factor, bilinear)
        self.up2 = Up(features[3], features[2] // factor, bilinear)
        self.up3 = Up(features[2], features[1] // factor, bilinear)
        self.up4 = Up(features[1], features[0], bilinear)
        self.outc = OutConv(features[0], out_channels)

        if deep_supervision:
            # 辅助分割头：挂在 up2(56res)/up3(112res) 解码输出上
            self.aux1_conv = OutConv(features[2] // factor, out_channels)
            self.aux2_conv = OutConv(features[1] // factor, out_channels)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder with skip connections
        u1 = self.up1(x5, x4)   # 1/8 分辨率
        u2 = self.up2(u1, x3)   # 1/4 分辨率
        u3 = self.up3(u2, x2)   # 1/2 分辨率
        u4 = self.up4(u3, x1)   # 全分辨率
        logits = self.outc(u4)

        if not self.deep_supervision:
            return logits

        # 深监督：辅助输出上采样到输入分辨率，与 mask 对齐计算 loss
        h, w = x.shape[2], x.shape[3]
        aux1 = F.interpolate(self.aux1_conv(u2), size=(h, w),
                             mode='bilinear', align_corners=True)
        aux2 = F.interpolate(self.aux2_conv(u3), size=(h, w),
                             mode='bilinear', align_corners=True)
        return [aux1, aux2, logits]  # 末尾为主输出


# =============================================================================
# 2. Attention U-Net
# =============================================================================

class AttentionUNet(nn.Module):
    """
    Attention U-Net: Learning Where to Look for the Pancreas

    Reference:
        Oktay et al. (2018) Attention U-Net: Learning Where to Look
        for the Pancreas. MIDL.
        https://arxiv.org/abs/1804.03999
    """

    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512, 1024],
                 bilinear=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear

        # Encoder
        self.inc = DoubleConv(in_channels, features[0])
        self.down1 = Down(features[0], features[1])
        self.down2 = Down(features[1], features[2])
        self.down3 = Down(features[2], features[3])
        factor = 2 if bilinear else 1
        self.down4 = Down(features[3], features[4] // factor)

        # Decoder with attention gates（最深层 skip 不门控，与 Oktay 原论文一致）
        self.up1 = Up(features[4], features[3] // factor, bilinear)
        self.up2 = Up(features[3], features[2] // factor, bilinear)
        self.att2 = AttentionGate(F_g=features[3] // factor, F_l=features[2],
                                  F_int=features[1] // factor)
        self.up3 = Up(features[2], features[1] // factor, bilinear)
        self.att3 = AttentionGate(F_g=features[2] // factor, F_l=features[1],
                                  F_int=features[0])
        self.up4 = Up(features[1], features[0], bilinear)
        self.att4 = AttentionGate(F_g=features[1] // factor, F_l=features[0],
                                  F_int=features[0] // 2)
        self.outc = OutConv(features[0], out_channels)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder：先上采样再门控 skip，与 Oktay 原论文一致
        # up1（最深层不门控）
        u1 = self.up1.up(x5)
        diff_y = x4.size()[2] - u1.size()[2]
        diff_x = x4.size()[3] - u1.size()[3]
        u1 = F.pad(u1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        x = self.up1.conv(torch.cat([x4, u1], dim=1))

        # up2（门控 x3）
        u2 = self.up2.up(x)
        diff_y = x3.size()[2] - u2.size()[2]
        diff_x = x3.size()[3] - u2.size()[3]
        u2 = F.pad(u2, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        g2 = self.att2(u2, x3)
        x = self.up2.conv(torch.cat([g2, u2], dim=1))

        # up3（门控 x2）
        u3 = self.up3.up(x)
        diff_y = x2.size()[2] - u3.size()[2]
        diff_x = x2.size()[3] - u3.size()[3]
        u3 = F.pad(u3, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        g3 = self.att3(u3, x2)
        x = self.up3.conv(torch.cat([g3, u3], dim=1))

        # up4（门控 x1）
        u4 = self.up4.up(x)
        diff_y = x1.size()[2] - u4.size()[2]
        diff_x = x1.size()[3] - u4.size()[3]
        u4 = F.pad(u4, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        g4 = self.att4(u4, x1)
        x = self.up4.conv(torch.cat([g4, u4], dim=1))

        logits = self.outc(x)
        return logits


# =============================================================================
# 3. U-Net++ (Nested U-Net)
# =============================================================================

class UNetPlusPlus(nn.Module):
    """
    UNet++: A Nested U-Net Architecture for Medical Image Segmentation
    Simplified implementation with dense skip connections.

    Reference:
        Zhou et al. (2018) UNet++: A Nested U-Net Architecture for
        Medical Image Segmentation. MICCAI Workshop on Deep Learning
        in Medical Image Analysis.
        https://arxiv.org/abs/1807.10165
    """

    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512],
                 deep_supervision=False):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            features: Feature dimensions at each level (length = depth)
            deep_supervision: Whether to use deep supervision on intermediate outputs
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.deep_supervision = deep_supervision
        depth = len(features)

        # Node collection: conv_{i}_{j} where i = level, j = convolution index
        # Following the UNet++ naming: X_{i,j}
        self.conv = nn.ModuleDict()

        # Level 0 nodes (encoder input)
        self.conv['0_0'] = DoubleConv(in_channels, features[0])

        # Encoder (leftmost column, X_{i,0})
        for i in range(1, depth):
            self.conv[f'{i}_0'] = Down(features[i - 1], features[i])

        # Internal nodes (X_{i,j} for j > 0)
        # For each level from bottom to top, we create internal nodes
        for j in range(1, depth):
            for i in range(depth - j):
                # Sum of channels from all incoming connections
                in_ch = features[i]  # from previous node at same level
                # Plus connections from lower level nodes
                for k in range(j):
                    in_ch += features[i + k + 1]
                self.conv[f'{i}_{j}'] = DoubleConv(in_ch, features[i])

        # Output convolutions
        self.out_convs = nn.ModuleDict()
        for j in range(1, depth):
            self.out_convs[f'out_{j}'] = OutConv(features[0], out_channels)
        # Final output from deepest connection
        self.out_final = OutConv(features[0], out_channels)

        self.depth = depth

    def forward(self, x):
        depth = self.depth
        # Store all node outputs
        X = {}

        # Level 0 input
        X['0_0'] = self.conv['0_0'](x)

        # Encoder (j=0 column)
        for i in range(1, depth):
            X[f'{i}_0'] = self.conv[f'{i}_0'](X[f'{i - 1}_0'])

        # Build nested skip connections
        for j in range(1, depth):
            for i in range(depth - j):
                # Collect inputs: previous node at same level + upsampled from lower level
                inputs = [X[f'{i}_{j - 1}']]
                for k in range(j):
                    upsampled = F.interpolate(
                        X[f'{i + k + 1}_{j - 1 - k}'],
                        size=X[f'{i}_{j - 1}'].shape[2:],
                        mode='bilinear', align_corners=True
                    )
                    inputs.append(upsampled)
                X[f'{i}_{j}'] = self.conv[f'{i}_{j}'](torch.cat(inputs, dim=1))

        # Output
        if self.deep_supervision and self.training:
            outputs = []
            for j in range(1, depth):
                outputs.append(self.out_convs[f'out_{j}'](X[f'0_{j}']))
            return outputs  # List of outputs for deep supervision

        return self.out_final(X[f'0_{depth - 1}'])


# =============================================================================
# 4. Lightweight UNet (for mobile/web deployment)
# =============================================================================

class LightweightUNet(nn.Module):
    """
    Lightweight U-Net with fewer parameters.
    Suitable for real-time inference in web applications.
    """

    def __init__(self, in_channels=3, out_channels=1, base_filters=32, bilinear=True):
        super().__init__()
        features = [base_filters, base_filters * 2, base_filters * 4,
                    base_filters * 8, base_filters * 16]
        factor = 2 if bilinear else 1

        # Encoder
        self.inc = DoubleConv(in_channels, features[0])
        self.down1 = Down(features[0], features[1])
        self.down2 = Down(features[1], features[2])
        self.down3 = Down(features[2], features[3])
        self.down4 = Down(features[3], features[4] // factor)

        # Decoder
        self.up1 = Up(features[4], features[3] // factor, bilinear)
        self.up2 = Up(features[3], features[2] // factor, bilinear)
        self.up3 = Up(features[2], features[1] // factor, bilinear)
        self.up4 = Up(features[1], features[0], bilinear)
        self.outc = OutConv(features[0], out_channels)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


# =============================================================================
# 5. DeepLabV3+
# =============================================================================

class ASPPConv(nn.Sequential):
    """Atrous Separable Convolution for ASPP."""

    def __init__(self, in_channels, out_channels, dilation):
        modules = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation,
                      dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        super().__init__(*modules)


class ASPPPooling(nn.Sequential):
    """Global average pooling branch for ASPP."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling module."""

    def __init__(self, in_channels, out_channels=256, atrous_rates=[6, 12, 18]):
        super().__init__()
        modules = []

        # 1x1 conv branch
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ))

        # Atrous conv branches
        for rate in atrous_rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))

        # Global pooling branch
        modules.append(ASPPPooling(in_channels, out_channels))

        self.convs = nn.ModuleList(modules)

        # Project
        self.project = nn.Sequential(
            nn.Conv2d(len(modules) * out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        x = torch.cat(res, dim=1)
        x = self.project(x)
        return x


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+: Encoder-Decoder with Atrous Separable Convolution
    Uses ResNet50 as backbone with ASPP for multi-scale context.

    Reference:
        Chen et al. (2018) Encoder-Decoder with Atrous Separable
        Convolution for Semantic Image Segmentation. ECCV.
        https://arxiv.org/abs/1802.02611
    """

    def __init__(self, in_channels=3, out_channels=1, backbone='resnet50',
                 pretrained=True, aspp_channels=256):
        """
        Args:
            in_channels: Number of input channels (3 for RGB)
            out_channels: Number of output channels (1 for binary segmentation)
            backbone: Backbone architecture ('resnet50' or 'resnet101')
            pretrained: Use ImageNet pretrained backbone
            aspp_channels: ASPP output channels
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Load backbone
        if backbone == 'resnet50':
            self.backbone = models.resnet50(weights='IMAGENET1K_V1' if pretrained else None)
            low_level_channels = 256    # resnet layer1 output channels
            aspp_in_channels = 2048     # resnet layer4 output channels
        elif backbone == 'resnet101':
            self.backbone = models.resnet101(weights='IMAGENET1K_V1' if pretrained else None)
            low_level_channels = 256
            aspp_in_channels = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Remove the original FC and avgpool
        self.backbone.avgpool = nn.Identity()
        self.backbone.fc = nn.Identity()

        # Extract layers for low-level and high-level features
        self.layer0 = nn.Sequential(
            self.backbone.conv1,
            self.backbone.bn1,
            self.backbone.relu,
            self.backbone.maxpool,
        )
        self.layer1 = self.backbone.layer1
        self.layer2 = self.backbone.layer2
        self.layer3 = self.backbone.layer3
        self.layer4 = self.backbone.layer4

        # ASPP module
        self.aspp = ASPP(aspp_in_channels, aspp_channels)

        # Low-level feature projection
        self.low_level_proj = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(aspp_channels + 48, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, out_channels, kernel_size=1),
        )

    def forward(self, x):
        input_size = x.shape[-2:]

        # Encoder
        x = self.layer0(x)        # 1/4 resolution
        low_level_feat = x
        x = self.layer1(x)        # 1/4
        x = self.layer2(x)        # 1/8
        x = self.layer3(x)        # 1/16
        x = self.layer4(x)        # 1/32

        # ASPP
        x = self.aspp(x)
        x = F.interpolate(x, size=low_level_feat.shape[-2:],
                          mode='bilinear', align_corners=False)

        # Low-level features
        low_level_feat = self.low_level_proj(low_level_feat)

        # Decoder
        x = torch.cat([x, low_level_feat], dim=1)
        x = self.decoder(x)

        # Upsample to original size
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)

        return x


# =============================================================================
# Factory function
# =============================================================================

def create_segmentation_model(model_name='unet', in_channels=3, out_channels=1,
                              pretrained=False, **kwargs):
    """
    Factory function to create segmentation models.

    Args:
        model_name: 'unet', 'attention_unet', 'unet_plus_plus', 'lightweight_unet'
        in_channels: Number of input channels
        out_channels: Number of output channels
        pretrained: Not used for these models (kept for API consistency)
        features: (unet 专用) 五层通道宽度列表，如 Lite32=[32,64,128,256,512]；
                  不传则用默认 64 宽五层

    Returns:
        PyTorch model
    """
    models_dict = {
        # unet 支持 features 透传：轻量部署件（seg_lite32_fp16.pt）自带 features 键，
        # 未传时保持默认 [64, 128, 256, 512, 1024]（教师定稿宽度，向后兼容）
        'unet': lambda: UNet(
            in_channels=in_channels, out_channels=out_channels,
            features=kwargs.get('features') or [64, 128, 256, 512, 1024],
        ),
        'unet_ds': lambda: UNet(
            in_channels=in_channels, out_channels=out_channels,
            deep_supervision=True  # 深监督 UNet：辅助头加速浅层收敛
        ),
        'attention_unet': lambda: AttentionUNet(
            in_channels=in_channels, out_channels=out_channels
        ),
        'unet_plus_plus': lambda: UNetPlusPlus(
            in_channels=in_channels, out_channels=out_channels,
            deep_supervision=True
        ),
        'lightweight_unet': lambda: LightweightUNet(
            in_channels=in_channels, out_channels=out_channels
        ),
        'deeplabv3plus': lambda: DeepLabV3Plus(
            in_channels=in_channels, out_channels=out_channels,
            backbone=kwargs.get('backbone', 'resnet50'),
            pretrained=kwargs.get('pretrained_backbone', pretrained),
        ),
    }

    if model_name not in models_dict:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Choose from {list(models_dict.keys())}"
        )

    return models_dict[model_name]()


if __name__ == '__main__':
    print("Testing segmentation models...\n")

    x = torch.randn(2, 3, 224, 224)

    for name in ['unet', 'attention_unet', 'unet_plus_plus', 'lightweight_unet', 'deeplabv3plus']:
        model = create_segmentation_model(name)
        y = model(x)
        params = sum(p.numel() for p in model.parameters())
        if isinstance(y, list):
            print(f"{name}: outputs={len(y)}, params={params:,}")
            print(f"  Output shape: {y[0].shape}")
        else:
            print(f"{name}: params={params:,}")
            print(f"  Output shape: {y.shape}")
