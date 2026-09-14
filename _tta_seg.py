"""
分割模型 TTA 评估（水平翻转 + 多尺度）
========================================
对 320 微调定稿（unet_bce_dice_b4_s320_ft/best_model.pth，best@28）统一口径三档评估：
  1. no TTA                : 应输出 Dice 0.8673（与 evaluation_results.json 一致，校验口径）
  2. 320 x 2flip           : 应输出 Dice 0.8697（水平翻转 sigmoid 概率平均）
  3. {288,320,352} x 2flip : 应输出 Dice 0.8707（★ 定稿配置）

设计依据（860 张全量实测，见 EXPERIMENTS.md 2.6）：
  - 排除 vflip/hvflip：上下翻转破坏解剖先验（4flip 掉至 0.8363）
  - 排除 384 超尺度：偏离训练尺度 ±20% 反噬（4 尺度掉至 0.8679）

口径：与 train.py evaluate() 一致（batch=4 / 320×320 输出对齐 / per-batch 平均 / AMP）

用法（项目根目录）：
    python _tta_seg.py
"""
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, '.')

from segmentation.dataset import create_segmentation_dataloaders
from segmentation.model import create_segmentation_model
from segmentation.train import hausdorff_distance


def predict_prob(model, images, scales, flips):
    """多尺度 × 多翻转的 sigmoid 概率平均。(N,3,320,320) → (N,1,320,320)
    注意：'unet' 输出为单张量；若换 unet_ds 需取 list 最后一项。
    """
    probs = []
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=True):
        for s in scales:
            xs = images if s == 320 else F.interpolate(
                images, size=(s, s), mode='bilinear', align_corners=False)
            for f in flips:
                xf = torch.flip(xs, dims=[3]) if f else xs
                out = torch.sigmoid(model(xf).float())
                if f:
                    out = torch.flip(out, dims=[3])
                if s != 320:
                    out = F.interpolate(out, size=(320, 320), mode='bilinear',
                                        align_corners=False)
                probs.append(out)
    return torch.stack(probs).mean(0)


def eval_pass(model, loader, device, scales, flips):
    """与 train.py evaluate() 相同口径：per-batch dice/iou/hd 平均"""
    smooth = 1e-6
    run_dice = run_iou = run_hd = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            prob = predict_prob(model, images, scales, flips)
            pred = (prob > 0.5).float()
            intersection = (pred * masks).sum()
            union = pred.sum() + masks.sum()
            dice = ((2 * intersection + smooth) / (union + smooth)).item()
            iou = ((intersection + smooth) / (union - intersection + smooth)).item()
            hd = hausdorff_distance(pred.squeeze(1), masks.squeeze(1))
            run_dice += dice
            run_iou += iou
            run_hd += hd
            n += 1
    return run_dice / n, run_iou / n, run_hd / n, n


if __name__ == '__main__':
    device = torch.device('cuda')
    model = create_segmentation_model(
        model_name='unet', in_channels=3, out_channels=1
    ).to(device)
    ckpt = torch.load('segmentation/checkpoints/unet_bce_dice_b4_s320_ft/best_model.pth',
                      map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"loaded best_model epoch {ckpt['epoch']} (dice@save {ckpt['best_test_dice']:.4f})")

    _, test_loader = create_segmentation_dataloaders(
        root_dir='.', batch_size=4, img_size=320, num_workers=2)

    configs = [
        ('no TTA                ', [320], ['']),
        ('320 x 2flip           ', [320], ['', 'h']),
        ('{288,320,352} x 2flip ', [288, 320, 352], ['', 'h']),
    ]
    for name, scales, flips in configs:
        t0 = time.time()
        d, i, h, n = eval_pass(model, test_loader, device, scales, flips)
        print(f'[{name}] Dice {d:.4f} | IoU {i:.4f} | HD {h:.2f} | {n} batches | {time.time()-t0:.0f}s')
