"""导出三模型集成 FP16 打包件（论文最终 Dice 0.8619）。

打包 UNet + UNet-DS + AttentionUNet 三个定稿 checkpoint 的 FP16 state_dict，
供 api_service / gradio_app / predict 部署加载，推理时 sigmoid 概率平均。
"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, r'C:\Users\25166\Desktop\毕业设计')
sys.stdout.reconfigure(encoding='utf-8')

from segmentation.model import create_segmentation_model

ROOT = Path(r'C:\Users\25166\Desktop\毕业设计')
SRCS = {
    'unet':           ROOT / 'segmentation/checkpoints/unet_bce_dice_b4/best_model.pth',
    'unet_ds':        ROOT / 'segmentation/checkpoints/unet_ds_bce_dice_b4/best_model.pth',
    'attention_unet': ROOT / 'segmentation/checkpoints/attention_unet_bce_dice_b4/best_model.pth',
}
OUT = ROOT / 'deploy_models/seg_ensemble_fp16.pt'


def main():
    archs, state_dicts = [], []
    total_mb = 0.0
    for arch, path in SRCS.items():
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        model = create_segmentation_model(arch, in_channels=3, out_channels=1)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        sd = {k: v.half() for k, v in model.state_dict().items()}
        archs.append(arch)
        state_dicts.append(sd)
        mb = sum(v.numel() * v.element_size() for v in sd.values()) / 1e6
        total_mb += mb
        print(f"  {arch:16s} 历史Dice {ckpt.get('best_test_dice', 0):.4f} → {mb:6.1f} MB")
    torch.save({
        'archs': archs,
        'state_dicts': state_dicts,
        'best_test_dice': 0.8619,   # 集成评估（_opt_seg.py 配置4）
        'best_test_iou': 0.7791,
        'best_test_hd': 12.91,
    }, OUT)
    print(f"\n导出成功: {OUT}")
    print(f"总大小: {total_mb:.1f} MB（FP32 单模型定稿 checkpoint 为 207MB）")


if __name__ == '__main__':
    main()
