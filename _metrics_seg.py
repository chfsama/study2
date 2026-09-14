"""分割模型扩展指标评估：PA / Sensitivity / Specificity + 原有 Dice / IoU / HD。

用法:
    python _metrics_seg.py             # 默认评估三模型集成版（论文最终 Dice 0.8619）
    python _metrics_seg.py unet        # 评估 UNet 单模型 FP16（0.8579）
    python _metrics_seg.py lite        # 评估 UNet-Lite32 轻量 FP16（4.32M，蒸馏定稿）

输出: 860 张测试集的像素级指标（全局聚合 + 每图平均）+ 图像级肿瘤检出率，
     报告保存到 deploy_models/seg_metrics_report.json。
"""
import sys
import json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, r'C:\Users\25166\Desktop\毕业设计')
sys.stdout.reconfigure(encoding='utf-8')

from segmentation.model import create_segmentation_model, UNet
from segmentation.dataset import create_segmentation_dataloaders
from segmentation.train import hausdorff_distance

ROOT = Path(r'C:\Users\25166\Desktop\毕业设计')
ENS = ROOT / 'deploy_models/seg_ensemble_fp16.pt'
UNET = ROOT / 'deploy_models/seg_unet_fp16.pt'
LITE = ROOT / 'deploy_models/seg_lite32_fp16.pt'
device = torch.device('cuda')


def load_predictor(tag):
    """返回 (predict_fn, 描述)。predict_fn(x_tensor_half) -> sigmoid 概率 (B,1,H,W)。"""
    if tag == 'lite':
        ckpt = torch.load(LITE, map_location='cpu', weights_only=False)
        feat = list(ckpt.get('features', [32, 64, 128, 256, 512]))
        m = UNet(in_channels=3, out_channels=1, features=feat)
        m.load_state_dict(ckpt['state_dict'])
        m.half().to(device).eval()
        n = sum(p.numel() for p in m.parameters()) / 1e6
        desc = (f"UNet-Lite{feat[0]} FP16 ({ckpt.get('best_test_dice_fp16', '?'):.4f}, "
                f"{n:.2f}M, 蒸馏轻量化)")
        return (lambda x: torch.sigmoid(m(x).float()), desc)

    if tag == 'unet':
        ckpt = torch.load(UNET, map_location='cpu', weights_only=False)
        m = create_segmentation_model('unet', in_channels=3, out_channels=1)
        m.load_state_dict(ckpt['state_dict'])
        m.half().to(device).eval()
        desc = f"UNet 单模型 FP16 (Dice {ckpt.get('best_test_dice_fp16', '?'):.4f})"
        return (lambda x: torch.sigmoid(m(x).float()), desc)

    ckpt = torch.load(ENS, map_location='cpu', weights_only=False)
    models = []
    for arch, sd in zip(ckpt['archs'], ckpt['state_dicts']):
        m = create_segmentation_model(arch, in_channels=3, out_channels=1)
        m.load_state_dict(sd)
        m.half().to(device).eval()
        models.append(m)
    desc = (f"三模型集成 FP16 (Dice {ckpt.get('best_test_dice', '?'):.4f}, "
            f"{'+'.join(ckpt['archs'])})")

    @torch.no_grad()
    def predict(x):
        p = None
        for m in models:
            out = m(x)
            if isinstance(out, list):
                out = out[-1]
            pi = torch.sigmoid(out.float())
            p = pi if p is None else p + pi
        return p / len(models)
    return predict, desc


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else 'ensemble'
    predict, desc = load_predictor(tag)
    print(f"评估目标: {desc}")

    _, test_loader = create_segmentation_dataloaders(
        root_dir='.', batch_size=4, img_size=224, num_workers=2)

    # 聚合累加器
    g_tp = g_fp = g_tn = g_fn = 0.0
    img_cm = []  # 逐图 (tp, fp, fn, tn)
    dice_sum = iou_sum = hd_sum = 0.0
    nb = 0
    gt_pos_detect = gt_pos_total = gt_neg_fp = gt_neg_total = 0.0

    with torch.no_grad():
        for batch in test_loader:
            x = batch['image'].half().to(device)
            y = batch['mask'].to(device)
            p = (predict(x) > 0.5).float()

            # 主口径：batch 级聚合（与 train.py / _opt_seg.py 历史报告一致）
            inter = (p * y).sum()
            union = p.sum() + y.sum()
            dice_sum += (2 * inter + 1e-6).item() / (union + 1e-6).item()
            iou_sum += (inter + 1e-6).item() / (union - inter + 1e-6).item()
            hd_sum += hausdorff_distance(p.squeeze(1), y.squeeze(1))
            nb += 1

            # 逐图混淆计数 → per-image 参考口径
            for i in range(p.shape[0]):
                pi_, yi_ = p[i], y[i]
                tp = (pi_ * yi_).sum().item()
                fp = pi_.sum().item() - tp
                fn = yi_.sum().item() - tp
                tn = yi_.numel() - tp - fp - fn
                img_cm.append((tp, fp, fn, tn))
                g_tp += tp; g_fp += fp; g_fn += fn; g_tn += tn

            # 图像级检测统计（含肿瘤金标准图的检出）
            y_any = y.sum(dim=(1, 2, 3)) > 0
            p_any = p.sum(dim=(1, 2, 3)) > 0
            gt_pos_total += y_any.sum().item()
            gt_neg_total += (~y_any).sum().item()
            gt_pos_detect += (y_any & p_any).sum().item()
            gt_neg_fp += ((~y_any) & p_any).sum().item()

    n_img = len(img_cm)
    # 主列：batch 聚合（dice/iou/hd 按批算后平均；PA/SE/SP 每批像素数恒等，
    #      全局 micro 与按批平均精确一致，直接取 micro）
    batch_agg = {
        'dice': dice_sum / nb,
        'iou': iou_sum / nb,
        'hd': hd_sum / nb,
        'pixel_accuracy': (g_tp + g_tn) / (g_tp + g_tn + g_fp + g_fn),
        'sensitivity': g_tp / (g_tp + g_fn + 1e-6),
        'specificity': g_tn / (g_tn + g_fp + 1e-6),
    }
    # 参考列：per-image 平均
    def _per_mean(fn):
        return float(np.mean([fn(tp, fp, fn_, tn) for tp, fp, fn_, tn in img_cm]))
    per_img = {
        'dice': _per_mean(lambda tp, fp, fn, tn: (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)),
        'iou': _per_mean(lambda tp, fp, fn, tn: (tp + 1e-6) / (tp + fp + fn + 1e-6)),
        'pixel_accuracy': _per_mean(lambda tp, fp, fn, tn: (tp + tn) / (tp + tn + fp + fn)),
        'sensitivity': _per_mean(lambda tp, fp, fn, tn: tp / (tp + fn + 1e-6)),
        'specificity': _per_mean(lambda tp, fp, fn, tn: tn / (tn + fp + 1e-6)),
    }
    detect = {
        'gt_tumor_images': int(gt_pos_total),
        'tumor_detection_rate': gt_pos_detect / gt_pos_total if gt_pos_total else 1.0,
        'gt_normal_images': int(gt_neg_total),
        'false_positive_rate_img': gt_neg_fp / gt_neg_total if gt_neg_total else 0.0,
    }

    print(f"\n=== 测试集扩展评估（{int(n_img)} 张）===")
    print("(主列与历史报告同口径：batch 级聚合，unet 单模型应≈0.8579)")
    print(f"{'指标':<18}{'batch聚合':>12}{'per-image':>12}")
    print("-" * 44)
    print(f"{'dice':<18}{batch_agg['dice']:>12.4f}{per_img['dice']:>12.4f}")
    print(f"{'iou':<18}{batch_agg['iou']:>12.4f}{per_img['iou']:>12.4f}")
    print(f"{'hd (px)':<18}{batch_agg['hd']:>12.2f}{'-':>12}")
    print(f"{'pixel_accuracy':<18}{batch_agg['pixel_accuracy']:>12.4f}{per_img['pixel_accuracy']:>12.4f}")
    print(f"{'sensitivity':<18}{batch_agg['sensitivity']:>12.4f}{per_img['sensitivity']:>12.4f}")
    print(f"{'specificity':<18}{batch_agg['specificity']:>12.4f}{per_img['specificity']:>12.4f}")
    print(f"\n图像级肿瘤检出率: {detect['tumor_detection_rate']*100:.2f}% "
          f"({detect['gt_tumor_images']} 张含肿瘤图中 "
          f"{round(detect['tumor_detection_rate']*detect['gt_tumor_images'])} 张检出)")
    print(f"图像级假阳率: {detect['false_positive_rate_img']*100:.2f}% "
          f"({detect['gt_normal_images']} 张正常图)")

    result = {'model': tag, 'desc': desc, 'num_images': int(n_img),
              'batch_aggregate': batch_agg, 'per_image_mean': per_img,
              'image_level': detect}
    out = ROOT / 'deploy_models/seg_metrics_report.json'
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n报告已保存: {out}")


if __name__ == '__main__':
    # Windows spawn 需要 main 保护（DataLoader num_workers>0 时子进程会重导入主模块）
    main()
