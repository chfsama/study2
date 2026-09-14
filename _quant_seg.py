"""分割定稿模型 FP16 量化评估与导出。

对比 FP32 vs FP16：测试集 Dice/IoU/HD + 单张推理延迟 + 模型体积，
量化精度损失 < 0.002 则合格，导出 deploy_models/seg_unet_fp16.pt。
"""
import sys
import time
import json
from pathlib import Path
import torch
sys.path.insert(0, r'C:\Users\25166\Desktop\毕业设计')
sys.stdout.reconfigure(encoding='utf-8')

from segmentation.model import create_segmentation_model
from segmentation.dataset import create_segmentation_dataloaders
from segmentation.train import hausdorff_distance

SRC = Path(r'C:\Users\25166\Desktop\毕业设计\segmentation\checkpoints\unet_bce_dice_b4\best_model.pth')
OUT = Path(r'C:\Users\25166\Desktop\毕业设计\deploy_models\seg_unet_fp16.pt')
device = torch.device('cuda')


def main():
    # ---------- 加载 FP32 定稿模型 ----------
    ckpt = torch.load(SRC, map_location='cpu', weights_only=False)
    model = create_segmentation_model('unet', in_channels=3, out_channels=1)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    print(f"加载定稿模型: Dice {ckpt.get('best_test_dice', 'N/A'):.4f} (epoch {ckpt.get('epoch', '?')})")

    # ---------- 测试集 ----------
    _, test_loader = create_segmentation_dataloaders(
        root_dir='.', batch_size=4, img_size=224, num_workers=2)

    @torch.no_grad()
    def evaluate(m, dtype):
        m.eval()
        m = m.to(dtype) if dtype == torch.float16 else m.float()
        dice_sum = iou_sum = hd_sum = 0.0
        n = 0
        for batch in test_loader:
            x = batch['image'].to(device, dtype=dtype)
            y = batch['mask'].to(device)
            out = m(x)
            if isinstance(out, list):
                out = out[-1]
            p = (torch.sigmoid(out.float()) > 0.5).float()
            inter = (p * y).sum(); union = p.sum() + y.sum()
            dice_sum += (2 * inter + 1e-6).item() / (union + 1e-6).item()
            iou_sum += (inter + 1e-6).item() / (union - inter + 1e-6).item()
            hd_sum += hausdorff_distance(p.squeeze(1), y.squeeze(1))
            n += 1
        return dice_sum / n, iou_sum / n, hd_sum / n

    def latency(m, dtype, iters=30):
        m = m.to(dtype) if dtype == torch.float16 else m.float()
        x = torch.randn(1, 3, 224, 224, device=device, dtype=dtype)
        with torch.no_grad():
            for _ in range(5):  # 预热
                m(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                m(x)
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1000  # ms

    print("\n=== 测试集评估（860 张）===")
    d32, i32, h32 = evaluate(model, torch.float32)
    torch.cuda.empty_cache()
    d16, i16, h16 = evaluate(model, torch.float16)
    print(f"{'精度':>6} | {'Dice':>8} {'IoU':>8} {'HD':>8}")
    print("-" * 40)
    print(f"{'FP32':>6} | {d32:8.4f} {i32:8.4f} {h32:8.2f}")
    print(f"{'FP16':>6} | {d16:8.4f} {i16:8.4f} {h16:8.2f}")
    print(f"{'Δ':>6} | {d16-d32:+8.4f} {i16-i32:+8.4f} {h16-h32:+8.2f}")

    print("\n=== 单张推理延迟（GPU, 30 次平均）===")
    l32 = latency(model, torch.float32)
    l16 = latency(model, torch.float16)
    print(f"FP32: {l32:.1f} ms/张 | FP16: {l16:.1f} ms/张 | 加速比: {l32/l16:.2f}x")

    # ---------- 体积对比 + 导出 ----------
    sd_fp32 = {k: v.float() for k, v in ckpt['model_state_dict'].items()}
    sd_fp16 = {k: v.half() for k, v in ckpt['model_state_dict'].items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'arch': 'unet', 'state_dict': sd_fp16,
                'best_test_dice_fp16': float(d16),
                'dice_fp32': float(d32), 'note': '分割定稿 FP16 量化版（state_dict 已 half）'}, OUT)
    print(f"\nFP32 state_dict: {sum(v.numel() for v in sd_fp32.values())*4/1e6:.1f} MB")
    print(f"FP16 state_dict: {sum(v.numel() for v in sd_fp16.values())*2/1e6:.1f} MB")
    print(f"导出成功: {OUT}")

    result = {'dice_fp32': d32, 'dice_fp16': d16, 'iou_fp32': i32, 'iou_fp16': i16,
              'hd_fp32': h32, 'hd_fp16': h16,
              'latency_ms_fp32': l32, 'latency_ms_fp16': l16,
              'pass': abs(d16 - d32) < 0.002}
    with open(OUT.with_suffix('.json'), 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\n量化合格: {result['pass']}（ΔDice < 0.002）")


if __name__ == '__main__':
    # Windows spawn 需要 main 保护（DataLoader num_workers>0 时子进程会重导入主模块）
    main()
