"""分割定稿模型零成本优化验证：模型集成 + 水平翻转 TTA + 最大连通域后处理。

论文标配技巧（无需重训，直接用已训模型）：
1. 多模型概率平均集成（nnU-Net 系框架标配）
2. 测试时增强 TTA（水平翻转，sigmoid 空间平均）
3. 最大连通域保留后处理（消除边缘碎块噪点）

对比表：每组配置在 860 张测试集全量评估 Dice / IoU / HD。
"""
import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, r'C:\Users\25166\Desktop\毕业设计')
sys.stdout.reconfigure(encoding='utf-8')

from scipy import ndimage
from segmentation.model import create_segmentation_model
from segmentation.dataset import create_segmentation_dataloaders
from segmentation.train import hausdorff_distance

ROOT = Path(r'C:\Users\25166\Desktop\毕业设计')
CKPTS = {
    'unet':           ROOT / 'segmentation/checkpoints/unet_bce_dice_b4/best_model.pth',
    'unet_ds':        ROOT / 'segmentation/checkpoints/unet_ds_bce_dice_b4/best_model.pth',
    'attention_unet': ROOT / 'segmentation/checkpoints/attention_unet_bce_dice_b4/best_model.pth',
}
device = torch.device('cuda')


def load(name):
    """加载 FP16 推理版模型，返回 (model, 历史最佳 Dice)"""
    ckpt = torch.load(CKPTS[name], map_location='cpu', weights_only=False)
    model = create_segmentation_model(name, in_channels=3, out_channels=1)
    model.load_state_dict(ckpt['model_state_dict'])
    model.half().to(device).eval()
    return model, float(ckpt.get('best_test_dice', 0.0))


@torch.no_grad()
def forward_prob(model, x):
    """单模型 sigmoid 概率图（fp32 返回）"""
    out = model(x)
    if isinstance(out, list):      # 深监督模型输出 [aux1, aux2, logits]
        out = out[-1]
    return torch.sigmoid(out.float())


@torch.no_grad()
def ensemble_prob(models, x, tta):
    """多模型概率平均；tta=True 时每模型额外跑一次水平翻转"""
    p = torch.zeros(x.shape[0], 1, x.shape[2], x.shape[3], device=device)
    for m in models:
        p += forward_prob(m, x)
        if tta:
            p += torch.flip(forward_prob(m, torch.flip(x, dims=[3])), dims=[3])
    return p / (len(models) * (2 if tta else 1))


def keep_largest(p):
    """最大连通域后处理：只保留预测 mask 中最大的连通分量（消除碎块噪点）"""
    binary = (p.cpu().numpy() > 0.5).astype(np.uint8)
    for i in range(binary.shape[0]):
        lab, n = ndimage.label(binary[i, 0])
        if n > 1:
            sizes = ndimage.sum(binary[i, 0], lab, range(1, n + 1))
            keep = np.argmax(sizes) + 1
            binary[i, 0] = (lab == keep).astype(np.uint8)
    return torch.from_numpy(binary).float().to(device)


@torch.no_grad()
def evaluate(models, tta=False, keep_largest_only=False):
    """全测试集评估（数据已缓存，只重复推理）"""
    dice_sum = iou_sum = hd_sum = 0.0
    n = 0
    for x, y in test_batches:
        p = ensemble_prob(models, x, tta)
        if keep_largest_only:
            p = keep_largest(p)
        else:
            p = (p > 0.5).float()
        y = y.to(device)
        inter = (p * y).sum()
        union = p.sum() + y.sum()
        dice_sum += (2 * inter + 1e-6).item() / (union + 1e-6).item()
        iou_sum += (inter + 1e-6).item() / (union - inter + 1e-6).item()
        hd_sum += hausdorff_distance(p.squeeze(1), y.squeeze(1))
        n += 1
    return dice_sum / n, iou_sum / n, hd_sum / n


def run_config(label, models, tta, keep_largest_only):
    t0 = time.time()
    d, i, h = evaluate(models, tta, keep_largest_only)
    names = '+'.join(model_to_tag[m] for m in models)
    suffix = (' + TTA' if tta else '') + (' + 最大连通域' if keep_largest_only else '')
    print(f"{label:<42} | {d:8.4f} {i:8.4f} {h:8.2f} | {time.time()-t0:5.1f}s")
    return {'config': names + suffix, 'models': names, 'tta': tta,
            'keep_largest': keep_largest_only, 'dice': d, 'iou': i, 'hd': h}


def main():
    # ---------- 缓存测试集（避免每配置重复读盘） ----------
    _, test_loader = create_segmentation_dataloaders(
        root_dir='.', batch_size=4, img_size=224, num_workers=2)
    global test_batches
    test_batches = [(b['image'].half().to(device), b['mask']) for b in test_loader]
    print(f"测试集已缓存: {sum(len(x) for x, _ in test_batches)} 张")

    # ---------- 加载已训模型（FP16 推理） ----------
    loaded = {}
    for name in CKPTS:
        m, d = load(name)
        loaded[name] = m
        print(f"加载 {name}: 历史最佳 Dice {d:.4f}")
    global model_to_tag
    model_to_tag = {loaded['unet']: 'UNet', loaded['unet_ds']: 'UNet-DS',
                    loaded['attention_unet']: 'AttUNet'}

    # ---------- 配置矩阵 ----------
    A, B, C = loaded['unet'], loaded['unet_ds'], loaded['attention_unet']
    configs = [
        ('1) UNet 单模型（基线，复核 0.8579）', [A], False, False),
        ('2) UNet + 水平翻转 TTA',               [A], True, False),
        ('3) UNet + UNet-DS 双模型集成',          [A, B], False, False),
        ('4) UNet+DS+AttUNet 三模型集成',         [A, B, C], False, False),
        ('5) 三模型集成 + TTA',                   [A, B, C], True, False),
        ('6) 配置5 + 最大连通域后处理',            [A, B, C], True, True),
    ]

    print("\n=== 测试集评估（860 张）===")
    print(f"{'配置':<42} | {'Dice':>8} {'IoU':>8} {'HD':>8} | 耗时")
    print('-' * 82)
    results = [run_config(label, models, tta, kl) for label, models, tta, kl in configs]

    # ---------- 小结 ----------
    best = max(results, key=lambda r: r['dice'])
    base = results[0]
    print("\n" + "=" * 60)
    print(f"最优: {best['config']} → Dice {best['dice']:.4f}, IoU {best['iou']:.4f}, HD {best['hd']:.2f}")
    print(f"较 UNet 基线({base['dice']:.4f})提升: {best['dice'] - base['dice']:+.4f} Dice")

    report_path = ROOT / 'deploy_models/seg_opt_report.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump({'baseline_dice': base['dice'], 'best': best, 'results': results},
                  f, ensure_ascii=False, indent=2)
    print(f"报告已保存: {report_path}")


if __name__ == '__main__':
    # Windows spawn：num_workers>0 的 DataLoader 需要 main 保护
    main()
