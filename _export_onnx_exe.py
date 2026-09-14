"""
为 exe 打包导出两个单文件 ONNX（纯 CPU onnxruntime 推理用）：
  1. deploy_models/exe_cls_efficientnet_b0.onnx   分类（logits，内嵌权重）
  2. deploy_models/exe_seg_lite32.onnx            分割（logits，UNet-Lite32）

输入预处理约定（与 predict.py / api_service.py / gradio_app.py 完全一致）：
  Resize(224,224) → ToTensor → Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
"""
import sys
from pathlib import Path
import numpy as np
import onnx
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).parent
DEPLOY = ROOT / 'deploy_models'
DEPLOY.mkdir(parents=True, exist_ok=True)

CLS_CKPT = ROOT / 'classification/checkpoints/efficientnet_b0/best_model.pth'
CLS_ONNX_DST = DEPLOY / 'exe_cls_efficientnet_b0.onnx'  # 内嵌单文件
SEG_PT = DEPLOY / 'seg_lite32_fp16.pt'                  # 轻量部署件（features 键 + fp16 state_dict）
SEG_ONNX_DST = DEPLOY / 'exe_seg_lite32.onnx'


def merge_single_onnx(path: Path):
    """torch>=2.x 新导出器默认拆 external data → 合并内嵌并校验。"""
    if Path(str(path) + '.data').exists():
        print(f"      检测到 external data 拆分 → 合并内嵌...")
        m = onnx.load(str(path))
        onnx.save(m, str(path))
        Path(str(path) + '.data').unlink()
    m2 = onnx.load(str(path))
    assert not [t for t in m2.graph.initializer if t.data_location == 1], 'external 残留'
    return path.stat().st_size / 1e6


def export_cls_onnx():
    """从定稿 checkpoint 导出 EfficientNet-B0（logits，与部署 .pt 同源）。"""
    from classification.model import create_model

    print(f"[1/2] 导出分类 EfficientNet-B0 → ONNX（定稿 checkpoint 同源）")
    model = create_model('efficientnet_b0', num_classes=4, pretrained=False)
    ck = torch.load(CLS_CKPT, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    print(f"      checkpoint Acc: {ck.get('best_test_acc', 'N/A')}")

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model, dummy, str(CLS_ONNX_DST),
        input_names=['input'], output_names=['output'],
        opset_version=18, do_constant_folding=True,
    )
    n = merge_single_onnx(CLS_ONNX_DST)
    print(f"      → {CLS_ONNX_DST.name} ({n:.2f}MB, 内嵌校验通过)")
    return n


def export_seg_onnx():
    """从 seg_lite32_fp16.pt 导出 UNet-Lite32（fp32 logits，静态 batch=1）。"""
    from segmentation.model import UNet

    print(f"[2/2] 导出分割 UNet-Lite32 → ONNX")
    ck = torch.load(SEG_PT, map_location='cpu', weights_only=False)
    feat = list(ck.get('features', [32, 64, 128, 256, 512]))
    model = UNet(in_channels=3, out_channels=1, features=feat)
    sd = {k: (v.float() if torch.is_floating_point(v) else v)
          for k, v in ck['state_dict'].items()}
    model.load_state_dict(sd)
    model.eval()
    print(f"      features={feat} | 部署件 Dice: {ck.get('best_test_dice_fp16', 'N/A'):.4f}")

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model, dummy, str(SEG_ONNX_DST),
        input_names=['input'], output_names=['output'],
        opset_version=18, do_constant_folding=True,
    )
    n = merge_single_onnx(SEG_ONNX_DST)
    print(f"      → {SEG_ONNX_DST.name} ({n:.2f}MB, 内嵌校验通过)")
    return n


if __name__ == '__main__':
    m1 = export_cls_onnx()
    m2 = export_seg_onnx()
    print(f"\n{'='*56}\n完成：分类 {m1:.2f}MB + 分割 {m2:.2f}MB = {m1+m2:.2f}MB")
