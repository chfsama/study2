"""
验证导出的 ONNX 和 TorchScript 模型
"""

import numpy as np
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms

# 预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def test_onnx_model(onnx_path):
    """验证 ONNX 模型"""
    print(f"\n{'='*60}")
    print(f"验证 ONNX 模型: {onnx_path}")
    print('='*60)

    import onnxruntime as ort

    # 加载 ONNX 模型
    session = ort.InferenceSession(str(onnx_path))
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # 测试推理
    dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
    outputs = session.run([output_name], {input_name: dummy_input})
    probs = np.exp(outputs[0]) / np.sum(np.exp(outputs[0]), axis=1)

    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {outputs[0].shape}")
    print(f"预测结果: {np.argmax(probs)}, 置信度: {np.max(probs):.4f}")
    print("ONNX 模型验证通过！")
    return True


def test_torchscript_model(ts_path):
    """验证 TorchScript 模型"""
    print(f"\n{'='*60}")
    print(f"验证 TorchScript 模型: {ts_path}")
    print('='*60)

    model = torch.jit.load(str(ts_path))
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        outputs = model(dummy_input)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_idx = torch.argmax(probabilities[0]).item()
        confidence = probabilities[0][predicted_idx].item()

    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {outputs.shape}")
    print(f"预测结果: {predicted_idx}, 置信度: {confidence:.4f}")
    print("TorchScript 模型验证通过！")
    return True


def test_with_real_image(ts_path, test_image_path):
    """用真实图片测试 TorchScript 模型"""
    print(f"\n{'='*60}")
    print(f"真实图片测试: {test_image_path}")
    print('='*60)

    model = torch.jit.load(str(ts_path))
    model.eval()

    image = Image.open(test_image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_idx = torch.argmax(probabilities[0]).item()
        confidence = probabilities[0][predicted_idx].item()

    class_names = ['glioma', 'meningioma', 'pituitary', 'no_tumor']
    print(f"原始图片: {test_image_path.name}")
    print(f"预测类别: {class_names[predicted_idx]}")
    print(f"置信度: {confidence:.4f} ({confidence*100:.2f}%)")
    print("各类别概率:")
    for i, cls in enumerate(class_names):
        print(f"  {cls}: {probabilities[0][i].item():.4f}")

    print("真实图片测试通过！")
    return True


if __name__ == '__main__':
    deploy_dir = Path('./deploy_models')
    onnx_path = deploy_dir / 'efficientnet_b0.onnx'
    ts_path = deploy_dir / 'efficientnet_b0.pt'

    # 1. 验证 ONNX
    test_onnx_model(onnx_path)

    # 2. 验证 TorchScript
    test_torchscript_model(ts_path)

    # 3. 用真实图片测试
    test_dir = Path('./classification_task/test')
    if test_dir.exists():
        # 找一张测试图片
        for cls_dir in sorted(test_dir.iterdir()):
            if cls_dir.is_dir():
                imgs = list(cls_dir.glob('*.jpg'))
                if imgs:
                    test_with_real_image(ts_path, imgs[0])
                    break
