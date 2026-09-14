"""
模型导出脚本
将 EfficientNet-B0 导出为 ONNX 和 TorchScript 格式
"""

import torch
import numpy as np
from pathlib import Path
from model import create_model


def export_to_onnx(model, output_path, img_size=224):
    """
    导出模型为 ONNX 格式
    """
    model.eval()
    # ONNX 导出需要模型在 CPU 上
    model_cpu = model.cpu()
    dummy_input = torch.randn(1, 3, img_size, img_size)

    torch.onnx.export(
        model_cpu,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        },
        opset_version=18,
        do_constant_folding=True,
    )
    print(f"ONNX 模型已导出: {output_path}")


def export_to_torchscript(model, output_path, img_size=224):
    """
    导出模型为 TorchScript 格式 (trace 方式)
    """
    model.eval()
    # TorchScript 导出使用 CPU
    model_cpu = model.cpu()
    dummy_input = torch.randn(1, 3, img_size, img_size)

    traced_model = torch.jit.trace(model_cpu, dummy_input)
    traced_model.save(output_path)
    print(f"TorchScript 模型已导出: {output_path}")


def main():
    # 配置
    checkpoint_dir = Path('./checkpoints/efficientnet_b0')
    model_path = checkpoint_dir / 'best_model.pth'
    output_dir = Path('./deploy_models')
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("EfficientNet-B0 模型导出")
    print("=" * 60)

    # 加载模型到 CPU (导出需要在 CPU 上进行)
    print(f"\n[1/3] 加载模型: {model_path}")
    model = create_model('efficientnet_b0', num_classes=4, pretrained=False)
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"    模型加载完成，最佳准确率: {checkpoint.get('best_test_acc', 'N/A')}")

    # 导出 ONNX
    print(f"\n[2/3] 导出 ONNX 格式...")
    onnx_path = output_dir / 'efficientnet_b0.onnx'
    export_to_onnx(model, str(onnx_path))

    # 导出 TorchScript
    print(f"\n[3/3] 导出 TorchScript 格式...")
    ts_path = output_dir / 'efficientnet_b0.pt'
    export_to_torchscript(model, str(ts_path))

    print(f"\n{'=' * 60}")
    print("导出完成！文件列表:")
    for f in output_dir.iterdir():
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name} ({size_mb:.2f} MB)")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
