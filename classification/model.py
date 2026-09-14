"""
Brain Tumor Classification Models
CNN architectures for BRISC 2025 dataset
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class BrainTumorCNN(nn.Module):
    """
    Custom CNN architecture for brain tumor classification.
    Designed specifically for MRI image classification with 4 classes.
    """

    def __init__(self, num_classes=4, dropout_rate=0.5):
        super(BrainTumorCNN, self).__init__()

        # Feature extraction layers
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Classifier layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 14 * 14, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes),
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize convolution and batch norm layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class ResNetClassifier(nn.Module):
    """
    Transfer learning using pre-trained ResNet18.
    Fine-tuned for brain tumor classification.

    Reference:
        He et al. (2016) Deep Residual Learning for Image Recognition. CVPR.
        https://arxiv.org/abs/1512.03385
    """

    def __init__(self, num_classes=4, pretrained=True):
        super(ResNetClassifier, self).__init__()

        # Load pre-trained ResNet18
        self.model = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)

        # Freeze early layers (optional - can be unfrozen during fine-tuning)
        for param in list(self.model.parameters())[:-20]:
            param.requires_grad = False

        # Replace final layer for our 4-class problem
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.model(x)


class EfficientNetClassifier(nn.Module):
    """
    Transfer learning using pre-trained EfficientNet-B0.
    Lightweight and efficient for medical imaging.

    Reference:
        Tan & Le (2019) EfficientNet: Rethinking Model Scaling for
        Convolutional Neural Networks. ICML.
        https://arxiv.org/abs/1905.11946
    """

    def __init__(self, num_classes=4, pretrained=True):
        super(EfficientNetClassifier, self).__init__()

        # Load pre-trained EfficientNet-B0
        self.model = models.efficientnet_b0(
            weights='IMAGENET1K_V1' if pretrained else None
        )

        # Replace classifier head
        num_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)


class EfficientNetBXClassifier(nn.Module):
    """
    Larger EfficientNet variants (B0-B4) for brain tumor classification.
    Higher capacity for capturing fine-grained MRI features.
    """

    def __init__(self, num_classes=4, variant='b0', pretrained=True):
        super(EfficientNetBXClassifier, self).__init__()

        variant_map = {
            'b0': models.efficientnet_b0,
            'b1': models.efficientnet_b1,
            'b2': models.efficientnet_b2,
            'b3': models.efficientnet_b3,
            'b4': models.efficientnet_b4,
        }
        if variant not in variant_map:
            raise ValueError(f"Unsupported variant: {variant}")

        weight = 'IMAGENET1K_V1' if pretrained else None
        self.model = variant_map[variant](weights=weight)

        num_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes),
        )

    def forward(self, x):
        return self.model(x)


# 预训练 B0 权重缓存（模块级，避免重复下载/加载）
_pretrained_b0_sd_cache = None


def _get_pretrained_b0_sd():
    """获取 ImageNet 预训练 B0 的 state_dict（带缓存）。"""
    global _pretrained_b0_sd_cache
    if _pretrained_b0_sd_cache is None:
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        _pretrained_b0_sd_cache = efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1
        ).state_dict()
    return _pretrained_b0_sd_cache


def load_scaled_pretrained(model):
    """将 ImageNet 预训练 B0 权重按通道/深度裁剪映射到缩放后的学生模型。

    缩放后的 EfficientNet（width/depth 复合缩放）与预训练权重形状不匹配，
    无法直接加载。本函数按学生各层实际形状对教师权重做前向裁剪：
    - Conv2d/Linear: 取输出/输入通道前缀（width 缩放）
    - BN 参数: 取通道前缀
    - depth 缩放: 学生层数少，天然跳过多余层

    使缩放学生继承 ImageNet 通用视觉特征（边缘/纹理/形状），
    避免从头训练的冷启动，大幅提升小模型特征质量。
    """
    teacher_sd = _get_pretrained_b0_sd()
    student_sd = model.state_dict()
    mapped = {}
    skipped = []
    for k, v in student_sd.items():
        tv = teacher_sd.get(k)
        if tv is None:
            skipped.append(k)  # 分类头等结构不匹配的层
            continue
        if v.dim() == 4:      # Conv2d weight (out, in, kh, kw)
            mapped[k] = tv[:v.shape[0], :v.shape[1]]
        elif v.dim() == 2:    # Linear weight (out, in)
            mapped[k] = tv[:v.shape[0], :v.shape[1]]
        elif v.dim() == 1:    # BN weight/bias/mean/var
            mapped[k] = tv[:v.shape[0]]
        else:                 # 标量（num_batches_tracked）
            mapped[k] = tv
    model.load_state_dict(mapped, strict=False)
    print(f"[预训练] 通道裁剪加载 {len(mapped)} 层权重 "
          f"(跳过 {len(skipped)} 层: 分类头等)")
    return mapped


class EfficientNetLiteClassifier(nn.Module):
    """
    EfficientNet-B0 轻量化版本（width/depth 复合缩放）。
    基于 EfficientNet 论文的复合缩放方法（Compound Scaling）：
    通过 width_mult 缩窄通道数、depth_mult 减少 MBConv 块数量，
    在保持 MBConv 结构不变的前提下大幅降低参数量。

    pretrained=True 时，将 ImageNet 预训练 B0 权重按通道/深度裁剪映射加载，
    继承通用视觉特征（避免缩放后从头训练的冷启动）。

    Reference:
        Tan & Le (2019) EfficientNet: Rethinking Model Scaling for
        Convolutional Neural Networks. ICML.
        https://arxiv.org/abs/1905.11946
    """

    def __init__(self, num_classes=4, pretrained=False,
                 width_mult=0.6, depth_mult=0.75):
        super(EfficientNetLiteClassifier, self).__init__()

        from torchvision.models.efficientnet import _efficientnet, _efficientnet_conf

        # 按复合缩放生成缩放后的 MBConv 配置
        setting, last_ch = _efficientnet_conf(
            'efficientnet_b0', width_mult=width_mult, depth_mult=depth_mult
        )
        self.width_mult = width_mult
        self.depth_mult = depth_mult

        self.model = _efficientnet(
            setting, dropout=0.3, last_channel=last_ch,
            weights=None, progress=False
        )

        # 通道裁剪加载 ImageNet 预训练权重（必须先于分类头替换）
        if pretrained:
            load_scaled_pretrained(self.model)

        # Replace classifier head
        num_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes),
        )

    def forward(self, x):
        return self.model(x)


class CBAM(nn.Module):
    """
    CBAM 注意力模块（Convolutional Block Attention Module）。
    依次应用通道注意力（Channel Attention）与空间注意力（Spatial Attention），
    自适应地强调重要通道和关键空间区域。

    Reference:
        Woo et al. (2018) CBAM: Convolutional Block Attention Module. ECCV.
        https://arxiv.org/abs/1807.06521
    """

    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        # 通道注意力：共享 MLP（压缩-激发）
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
        )
        # 空间注意力：7x7 卷积聚合平均/最大池化特征
        self.spatial_conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size,
            padding=kernel_size // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # --- 通道注意力 ---
        avg_out = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
        max_out = F.adaptive_max_pool2d(x, 1).view(x.size(0), -1)
        attn = self.sigmoid(self.mlp(avg_out) + self.mlp(max_out))
        x = x * attn.view(x.size(0), x.size(1), 1, 1)

        # --- 空间注意力 ---
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.spatial_conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class EfficientNetCBAMClassifier(nn.Module):
    """
    EfficientNet-B0 轻量化 + CBAM 注意力增强。
    在 width/depth 复合缩放的基础上，在每个 MBConv stage 之后插入 CBAM 模块，
    强化通道与空间两个维度的特征选择能力，弥补小模型容量不足的短板。
    """

    def __init__(self, num_classes=4, pretrained=False,
                 width_mult=0.6, depth_mult=0.75, reduction=16):
        super(EfficientNetCBAMClassifier, self).__init__()

        from torchvision.models.efficientnet import (
            _efficientnet, _efficientnet_conf, MBConv,
        )

        # 按复合缩放生成缩放后的 MBConv 配置
        setting, last_ch = _efficientnet_conf(
            'efficientnet_b0', width_mult=width_mult, depth_mult=depth_mult
        )
        self.width_mult = width_mult
        self.depth_mult = depth_mult

        # 缩放后无匹配的预训练权重，从头训练
        self.model = _efficientnet(
            setting, dropout=0.3, last_channel=last_ch,
            weights=None, progress=False
        )

        # 通道裁剪加载 ImageNet 预训练权重（必须先于 CBAM 插入）
        if pretrained:
            load_scaled_pretrained(self.model)

        # 在每个 MBConv stage 后插入 CBAM（features[0]=stem, [8]=final conv，跳过）
        new_features = []
        cbam_count = 0
        for module in self.model.features:
            new_features.append(module)
            # MBConv stage：子模块为 MBConv 的 Sequential
            if (isinstance(module, nn.Sequential) and len(module) > 0
                    and isinstance(module[0], MBConv)):
                out_ch = module[-1].out_channels
                new_features.append(CBAM(out_ch, reduction=reduction))
                cbam_count += 1
        self.model.features = nn.Sequential(*new_features)
        print(f"已插入 {cbam_count} 个 CBAM 注意力模块 (reduction={reduction})")

        # Replace classifier head
        num_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes),
        )

    def forward(self, x):
        return self.model(x)


class SpatialAttention(nn.Module):
    """
    空间注意力模块（Spatial Attention）。
    沿通道维度计算平均/最大池化，经卷积生成空间权重图，
    强调关键空间区域（如肿瘤病灶位置）。

    与 CBAM 的区别：不含通道注意力分支——
    EfficientNet 的 MBConv 自带 SE 通道注意力，避免重复；
    且浅层通道数少时通道 MLP 易退化（reduction 后隐藏层过窄）。

    Reference:
        Woo et al. (2018) CBAM: Convolutional Block Attention Module. ECCV.
        https://arxiv.org/abs/1807.06521
    """

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        # 2 通道（avg + max）-> 1 通道权重图
        self.conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size,
            padding=kernel_size // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class EfficientNetDeepSAClassifier(nn.Module):
    """
    EfficientNet-B0 轻量化 + 深层空间注意力增强。
    仅在 stage 5-7（高层语义特征，通道 48/84/144）插入空间注意力：
    - 浅层专注边缘/纹理等基础特征，不受注意力干扰
    - 高层专注肿瘤病灶区域定位，弥补小模型容量不足
    - 复用 MBConv 自带 SE 通道注意力，只补空间维度，参数增量极小
    """

    def __init__(self, num_classes=4, pretrained=False,
                 width_mult=0.6, depth_mult=0.75):
        super(EfficientNetDeepSAClassifier, self).__init__()

        from torchvision.models.efficientnet import (
            _efficientnet, _efficientnet_conf, MBConv,
        )

        # 按复合缩放生成缩放后的 MBConv 配置
        setting, last_ch = _efficientnet_conf(
            'efficientnet_b0', width_mult=width_mult, depth_mult=depth_mult
        )
        self.width_mult = width_mult
        self.depth_mult = depth_mult

        # 缩放后无匹配的预训练权重，从头训练
        self.model = _efficientnet(
            setting, dropout=0.3, last_channel=last_ch,
            weights=None, progress=False
        )

        # 通道裁剪加载 ImageNet 预训练权重（必须先于空间注意力插入）
        if pretrained:
            load_scaled_pretrained(self.model)

        # 只在 stage 5-7（features[5]/[6]/[7]）后插入空间注意力
        # features: [0]=stem, [1..7]=MBConv stage, [8]=final conv
        new_features = []
        sa_count = 0
        for idx, module in enumerate(self.model.features):
            new_features.append(module)
            if (idx in (5, 6, 7) and isinstance(module, nn.Sequential)
                    and len(module) > 0 and isinstance(module[0], MBConv)):
                new_features.append(SpatialAttention(kernel_size=7))
                sa_count += 1
        self.model.features = nn.Sequential(*new_features)
        print(f"已插入 {sa_count} 个空间注意力模块（stage 5-7）")

        # Replace classifier head
        num_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes),
        )

    def forward(self, x):
        return self.model(x)


class ViTClassifier(nn.Module):
    """
    Vision Transformer (ViT) for brain tumor classification.
    Uses pre-trained ViT-B/16 from torchvision.
    Captures global contextual dependencies via self-attention,
    which is beneficial for MRI where tumor spatial relationships matter.

    Reference:
        Dosovitskiy et al. (2021) An Image is Worth 16x16 Words:
        Transformers for Image Recognition at Scale. ICLR.
        https://arxiv.org/abs/2010.11929
    """

    def __init__(self, num_classes=4, pretrained=True, variant='vit_b_16'):
        super(ViTClassifier, self).__init__()

        variant_map = {
            'vit_b_16': models.vit_b_16,
            'vit_b_32': models.vit_b_32,
            'vit_l_16': models.vit_l_16,
        }
        if variant not in variant_map:
            raise ValueError(f"Unsupported ViT variant: {variant}")

        weight = 'IMAGENET1K_V1' if pretrained else None
        self.model = variant_map[variant](weights=weight, image_size=224)

        # Replace classifier head
        num_features = self.model.heads.head.in_features
        self.model.heads.head = nn.Sequential(
            nn.LayerNorm(num_features),
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.model(x)


class SwinTransformerClassifier(nn.Module):
    """
    Swin Transformer for brain tumor classification.
    Hierarchical feature extraction with shifted window attention.
    Efficient for dense prediction tasks while capturing global context.

    Reference:
        Liu et al. (2021) Swin Transformer: Hierarchical Vision
        Transformer using Shifted Windows. ICCV.
        https://arxiv.org/abs/2103.14030
    """

    def __init__(self, num_classes=4, pretrained=True, variant='swin_t'):
        super(SwinTransformerClassifier, self).__init__()

        variant_map = {
            'swin_t': models.swin_t,
            'swin_s': models.swin_s,
            'swin_b': models.swin_b,
        }
        if variant not in variant_map:
            raise ValueError(f"Unsupported Swin variant: {variant}")

        weight = 'IMAGENET1K_V1' if pretrained else None
        self.model = variant_map[variant](weights=weight)

        # Replace classifier head
        num_features = self.model.head.in_features
        self.model.head = nn.Sequential(
            nn.LayerNorm(num_features),
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.model(x)


class ConvNeXtClassifier(nn.Module):
    """
    ConvNeXt for brain tumor classification.
    Modern pure-convolutional architecture rivalling Transformers.
    Achieves competitive accuracy with lower computational cost.

    Reference:
        Liu et al. (2022) A ConvNet for the 2020s. CVPR.
        https://arxiv.org/abs/2201.03545
    """

    def __init__(self, num_classes=4, pretrained=True, variant='convnext_tiny'):
        super(ConvNeXtClassifier, self).__init__()

        variant_map = {
            'convnext_tiny': models.convnext_tiny,
            'convnext_small': models.convnext_small,
            'convnext_base': models.convnext_base,
        }
        if variant not in variant_map:
            raise ValueError(f"Unsupported ConvNeXt variant: {variant}")

        weight = 'IMAGENET1K_V1' if pretrained else None
        self.model = variant_map[variant](weights=weight)

        # Replace classifier head
        num_features = self.model.classifier[2].in_features
        self.model.classifier = nn.Sequential(
            nn.LayerNorm(num_features, eps=1e-6),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.model(x)


def create_model(model_name='custom_cnn', num_classes=4, pretrained=True, **kwargs):
    """
    Factory function to create different model architectures.

    Args:
        model_name: 'custom_cnn', 'resnet18', 'efficientnet_b0', 'vit', 'swin', 'convnext'
        num_classes: Number of output classes
        pretrained: Whether to use pre-trained weights (for transfer learning models)
        **kwargs: Additional args like 'variant' for model variants

    Returns:
        PyTorch model
    """
    models_dict = {
        'custom_cnn': lambda: BrainTumorCNN(num_classes=num_classes),
        'resnet18': lambda: ResNetClassifier(num_classes=num_classes, pretrained=pretrained),
        'efficientnet_b0': lambda: EfficientNetClassifier(num_classes=num_classes, pretrained=pretrained),
        'efficientnet_lite': lambda: EfficientNetLiteClassifier(
            num_classes=num_classes, pretrained=pretrained,
            width_mult=kwargs.get('width_mult', 0.6),
            depth_mult=kwargs.get('depth_mult', 0.75),
        ),
        'efficientnet_cbam': lambda: EfficientNetCBAMClassifier(
            num_classes=num_classes, pretrained=pretrained,
            width_mult=kwargs.get('width_mult', 0.6),
            depth_mult=kwargs.get('depth_mult', 0.75),
        ),
        'efficientnet_deepsa': lambda: EfficientNetDeepSAClassifier(
            num_classes=num_classes, pretrained=pretrained,
            width_mult=kwargs.get('width_mult', 0.6),
            depth_mult=kwargs.get('depth_mult', 0.75),
        ),
        'efficientnet_bx': lambda: EfficientNetBXClassifier(
            num_classes=num_classes, pretrained=pretrained,
            variant=kwargs.get('variant', 'b0')
        ),
        'vit': lambda: ViTClassifier(
            num_classes=num_classes, pretrained=pretrained,
            variant=kwargs.get('variant', 'vit_b_16')
        ),
        'swin': lambda: SwinTransformerClassifier(
            num_classes=num_classes, pretrained=pretrained,
            variant=kwargs.get('variant', 'swin_t')
        ),
        'convnext': lambda: ConvNeXtClassifier(
            num_classes=num_classes, pretrained=pretrained,
            variant=kwargs.get('variant', 'convnext_tiny')
        ),
    }

    if model_name not in models_dict:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(models_dict.keys())}")

    return models_dict[model_name]()


if __name__ == '__main__':
    # Test model creation
    print("Testing model architectures...\n")

    # Test custom CNN
    print("1. Custom CNN:")
    model = create_model('custom_cnn')
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    # Test ResNet18
    print("2. ResNet18:")
    model = create_model('resnet18')
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    # Test EfficientNet-B0
    print("3. EfficientNet-B0:")
    model = create_model('efficientnet_b0')
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test ViT
    print("4. ViT-B/16:")
    model = create_model('vit', variant='vit_b_16')
    y = model(x)
    print(f"   Output shape: {y.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test Swin Transformer
    print("5. Swin-T:")
    model = create_model('swin', variant='swin_t')
    y = model(x)
    print(f"   Output shape: {y.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test ConvNeXt
    print("6. ConvNeXt-Tiny:")
    model = create_model('convnext', variant='convnext_tiny')
    y = model(x)
    print(f"   Output shape: {y.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
