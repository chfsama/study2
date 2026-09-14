"""
EfficientNet-B0 Gradio Web 交互界面
支持分类、分割、双模型联合分析三种模式
"""

try:
    import gradio as gr
except ImportError:
    print("=" * 60)
    print("错误: 未找到 gradio 模块!")
    print("请使用 deep 环境运行本程序:")
    print("  & C:/Users/25166/miniconda3/envs/deep/python.exe gradio_app.py")
    print("=" * 60)
    exit(1)

import torch
from PIL import Image
from pathlib import Path
import numpy as np
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from classification.model import create_model
from segmentation.model import create_segmentation_model

# ---------- 配置 ----------
CLS_MODEL_PATH = 'classification/checkpoints/efficientnet_b0/best_model.pth'
# 分割模型：UNet-Lite32 轻量版（部署默认 Dice 0.8523 / 8.6MB）优先 →
#    集成版（论文最终 Dice 0.8619，保留对照）→ FP16 单模型 → FP32 定稿
#    SEG_MODEL=lite|ensemble|unet 环境变量可强制指定某件
import os as _os
_seg_force = _os.environ.get('SEG_MODEL')
SEG_MODEL_PATHS = ['deploy_models/seg_lite32_fp16.pt',
                   'deploy_models/seg_ensemble_fp16.pt',
                   'deploy_models/seg_unet_fp16.pt',
                   'segmentation/checkpoints/unet_bce_dice_b4/best_model.pth']
if _seg_force:
    _names = {'lite': 'seg_lite32_fp16.pt', 'ensemble': 'seg_ensemble_fp16.pt',
              'unet': 'seg_unet_fp16.pt'}
    _target = _names.get(_seg_force.strip().lower())
    if _target:
        SEG_MODEL_PATHS = [p for p in SEG_MODEL_PATHS if Path(p).name == _target]
        print(f"SEG_MODEL={_seg_force.strip().lower()} → 强制加载 {_target}")
    else:
        print(f"SEG_MODEL 取值无效（{_seg_force}），可选 lite/ensemble/unet，按默认顺序加载")
SEG_MODEL_PATH = next((p for p in SEG_MODEL_PATHS if Path(p).exists()), SEG_MODEL_PATHS[0])

CLASS_NAMES = ['glioma', 'meningioma', 'pituitary', 'no_tumor']
CLASS_LABELS = {
    'glioma': '胶质瘤 (Glioma)',
    'meningioma': '脑膜瘤 (Meningioma)',
    'pituitary': '垂体瘤 (Pituitary)',
    'no_tumor': '无肿瘤 (No Tumor)',
}


# ---------- 工具函数 ----------
def get_device():
    try:
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"  使用 GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device('cpu')
            print("  使用 CPU")
    except Exception:
        device = torch.device('cpu')
    return device


DEVICE = get_device()
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ---------- 加载所有可用模型 ----------
models_loaded = {}

# 1. 分类模型
if Path(CLS_MODEL_PATH).exists():
    cls_model = create_model('efficientnet_b0', num_classes=4, pretrained=False)
    ckpt = torch.load(CLS_MODEL_PATH, map_location=DEVICE, weights_only=False)
    cls_model.load_state_dict(ckpt['model_state_dict'])
    cls_model.to(DEVICE)
    cls_model.eval()
    models_loaded['classification'] = {
        'model': cls_model,
        'best_acc': ckpt.get('best_test_acc', 'N/A'),
    }
    print(f"分类模型加载完成，最佳准确率: {ckpt.get('best_test_acc', 'N/A')}")
else:
    print("提示: 分类模型未找到")

# 2. 分割模型：三模型集成版（论文最终 Dice 0.8619）优先 → FP16 量化 → 定稿 checkpoint
if Path(SEG_MODEL_PATH).exists():
    ckpt = torch.load(SEG_MODEL_PATH, map_location=DEVICE, weights_only=False)
    if 'state_dicts' in ckpt:  # 三模型集成打包件：UNet+UNet-DS+AttUNet
        seg_models = []
        for arch, sd in zip(ckpt['archs'], ckpt['state_dicts']):
            m = create_segmentation_model(arch, in_channels=3, out_channels=1)
            m.load_state_dict(sd)
            m.half().to(DEVICE).eval()
            seg_models.append(m)
        seg_model = seg_models
        seg_is_fp16 = True
        best_dice = ckpt.get('best_test_dice', 'N/A')
        tag = '（三模型集成版）'
    else:
        seg_model = create_segmentation_model('unet', in_channels=3, out_channels=1,
                                              features=ckpt.get('features'))
        seg_is_fp16 = 'state_dict' in ckpt  # FP16 量化版键名
        seg_model.load_state_dict(ckpt['state_dict' if seg_is_fp16 else 'model_state_dict'])
        if seg_is_fp16:
            seg_model.half()
        seg_model.to(DEVICE)
        seg_model.eval()
        best_dice = ckpt.get('best_test_dice_fp16', ckpt.get('best_test_dice', 'N/A'))
        tag = ('（UNet-Lite32 轻量版）' if ckpt.get('features')
               else '（FP16 量化版）' if seg_is_fp16 else '')
    models_loaded['segmentation'] = {
        'model': seg_model,
        'is_fp16': seg_is_fp16,
        'best_dice': best_dice,
    }
    print(f"分割模型加载完成{tag}，Dice: {best_dice}")
else:
    print("提示: 分割模型未找到")



# ---------- 推理函数 ----------

@torch.no_grad()
def _seg_prob_map(input_tensor):
    """分割概率图：三模型集成时 sigmoid 概率平均，单模型按 dtype 自适应"""
    seg = models_loaded['segmentation']
    model = seg['model']
    if isinstance(model, list):  # 三模型集成：概率平均（论文最终 Dice 0.8619）
        x = input_tensor.half()
        p = None
        for m in model:
            out = m(x)
            if isinstance(out, list):
                out = out[-1]
            pi = torch.sigmoid(out.float())
            p = pi if p is None else p + pi
        return (p / len(model))[0, 0].cpu().numpy()
    x = input_tensor.half() if seg.get('is_fp16') else input_tensor
    out = model(x)
    if isinstance(out, list):
        out = out[-1]
    return torch.sigmoid(out).float()[0, 0].cpu().numpy()


def _fig_to_pil(fig):
    """matplotlib Figure → PIL RGB 图片（Agg 后端渲染后回收 fig）"""
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    img = Image.fromarray(buf[:, :, :3])
    plt.close(fig)
    return img


def predict_classification(image):
    """分类模式"""
    if image is None:
        return "请先上传 MRI 图片", None
    if 'classification' not in models_loaded:
        return "分类模型未加载，请先训练", None

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert('RGB')
    else:
        image = image.convert('RGB')

    input_tensor = inference_transform(image).unsqueeze(0).to(DEVICE)
    cls_model = models_loaded['classification']['model']

    with torch.no_grad():
        outputs = cls_model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_idx = torch.argmax(probabilities).item()
    predicted_class = CLASS_NAMES[predicted_idx]
    confidence = probabilities[predicted_idx].item()

    # 结果文本
    result_text = f"""
## 分类结果

| 项目 | 值 |
|------|-----|
| **预测类别** | **{CLASS_LABELS[predicted_class]}** |
| **置信度** | **{confidence:.4f} ({confidence*100:.2f}%)** |
"""
    for i, cls in enumerate(CLASS_NAMES):
        prob = probabilities[i].item()
        result_text += f"- {CLASS_LABELS[cls]}: `{prob:.4f} ({prob*100:.2f}%)`\n"

    # 概率柱状图
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ['#3498db'] * 4
    colors[predicted_idx] = '#e74c3c'
    probs = [probabilities[i].item() for i in range(4)]
    labels_display = [CLASS_LABELS[cls] for cls in CLASS_NAMES]
    bars = ax.barh(labels_display, probs, color=colors, alpha=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel('Probability')
    ax.set_title(f'分类结果: {CLASS_LABELS[predicted_class]} ({confidence:.2%})',
                 fontsize=14, fontweight='bold')
    for bar, prob in zip(bars, probs):
        ax.text(prob + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{prob:.3f}', va='center')
    plt.tight_layout()
    plt.close(fig)

    return result_text, fig


def predict_segmentation(image):
    """分割模式"""
    if image is None:
        return "请先上传 MRI 图片", None, None
    if 'segmentation' not in models_loaded:
        return "分割模型未加载，请先运行 train_segmentation.py", None, None

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert('RGB')
    else:
        image = image.convert('RGB')

    input_tensor = inference_transform(image).unsqueeze(0).to(DEVICE)
    prob_map = _seg_prob_map(input_tensor)

    binary_mask = (prob_map > 0.5).astype(np.uint8)
    tumor_pixels = int(binary_mask.sum())
    tumor_ratio = float(tumor_pixels / binary_mask.size)

    # 可视化：三张独立图 → Gallery（点击任一张弹出放大查看）
    from matplotlib.cm import jet
    image_np = np.array(image.resize((224, 224)))
    colored_mask = jet(prob_map)[:, :, :3]
    overlay = 0.6 * image_np / 255.0 + 0.4 * colored_mask
    overlay = (overlay / overlay.max() * 255).astype(np.uint8)
    hot_cm = plt.get_cmap('hot')
    mask_rgb = (hot_cm(binary_mask.astype(np.float32))[..., :3] * 255).astype(np.uint8)

    gallery = [
        (image, '原始 MRI'),
        (Image.fromarray(mask_rgb), f'分割掩膜（肿瘤区域 {tumor_pixels} 像素）'),
        (Image.fromarray(overlay), f'叠加显示（肿瘤占比 {tumor_ratio:.2%}）'),
    ]

    result_text = f"""
## 分割结果

| 项目 | 值 |
|------|-----|
| **是否检测到肿瘤** | **{'是' if tumor_pixels > 0 else '否'}** |
| **肿瘤区域像素数** | **{tumor_pixels}** |
| **肿瘤占比** | **{tumor_ratio:.4f} ({tumor_ratio*100:.2f}%)** |
"""

    return result_text, gallery, f"肿瘤占比: {tumor_ratio:.2%}"


def predict_combined(image):
    """双模型联合分析：分类模型 + 分割模型独立运行，同时输出结果"""
    if image is None:
        return "请先上传 MRI 图片", None, ""
    if 'classification' not in models_loaded:
        return "分类模型未加载，请先训练", None, ""
    if 'segmentation' not in models_loaded:
        return "分割模型未加载，请先运行 train_segmentation.py", None, ""

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert('RGB')
    else:
        image = image.convert('RGB')

    input_tensor = inference_transform(image).unsqueeze(0).to(DEVICE)
    cls_model = models_loaded['classification']['model']

    with torch.no_grad():
        # 1. 分类
        cls_outputs = cls_model(input_tensor)
        probabilities = torch.softmax(cls_outputs, dim=1)[0]
        predicted_idx = torch.argmax(probabilities).item()
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = probabilities[predicted_idx].item()

        # 2. 分割（集成概率平均 / FP16 转 half 由 _seg_prob_map 统一处理）
        prob_map = _seg_prob_map(input_tensor)

    binary_mask = (prob_map > 0.5).astype(np.uint8)
    tumor_pixels = int(binary_mask.sum())
    tumor_ratio = float(tumor_pixels / binary_mask.size)

    # 可视化：四张独立图 → Gallery（点击任一张弹出放大查看）
    from matplotlib.cm import jet
    image_np = np.array(image.resize((224, 224)))
    colored_mask = jet(prob_map)[:, :, :3]
    overlay = 0.6 * image_np / 255.0 + 0.4 * colored_mask
    overlay = (overlay / overlay.max() * 255).astype(np.uint8)
    hot_cm = plt.get_cmap('hot')
    mask_rgb = (hot_cm(binary_mask.astype(np.float32))[..., :3] * 255).astype(np.uint8)

    # 各类别概率分布（matplotlib → PIL）
    fig, ax = plt.subplots(figsize=(7, 4.5))
    probs = [probabilities[i].item() for i in range(4)]
    labels_display = [CLASS_LABELS[cls] for cls in CLASS_NAMES]
    colors = ['#3498db'] * 4
    colors[predicted_idx] = '#e74c3c'
    bars = ax.barh(labels_display, probs, color=colors, alpha=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel('Probability', fontsize=12)
    ax.set_title('各类别概率分布', fontsize=13, fontweight='bold')
    for bar, prob in zip(bars, probs):
        ax.text(prob + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{prob:.3f}', va='center')
    plt.tight_layout()
    prob_pil = _fig_to_pil(fig)

    gallery = [
        (image, f'分类: {CLASS_LABELS[predicted_class]}（置信度 {confidence:.2%}）'),
        (Image.fromarray(mask_rgb), f'分割掩膜（肿瘤区域 {tumor_pixels} 像素）'),
        (Image.fromarray(overlay), f'叠加显示（肿瘤占比 {tumor_ratio:.2%}）'),
        (prob_pil, '各类别概率分布'),
    ]

    result_text = f"""
## 双模型联合分析结果

### 分类结果（EfficientNet-B0）
| 项目 | 值 |
|------|-----|
| **预测类别** | **{CLASS_LABELS[predicted_class]}** |
| **置信度** | **{confidence:.4f} ({confidence*100:.2f}%)** |

### 分割结果（U-Net）
| 项目 | 值 |
|------|-----|
| **是否检测到肿瘤** | **{'是' if tumor_pixels > 0 else '否'}** |
| **肿瘤区域像素数** | **{tumor_pixels}** |
| **肿瘤占比** | **{tumor_ratio:.4f} ({tumor_ratio*100:.2f}%)** |
"""

    return result_text, gallery, f"类别: {CLASS_LABELS[predicted_class]} | 肿瘤占比: {tumor_ratio:.2%}"


# ---------- 全局变量（供回调使用） ----------
cls_model = models_loaded.get('classification', {}).get('model')
seg_model = models_loaded.get('segmentation', {}).get('model')


# ---------- Gradio 界面 ----------
title = "脑肿瘤MRI智能分析系统"
description = f"""
### 上传脑部 MRI 扫描图像，进行智能分析

**支持三种分析模式**:
- **分类模式**: 判断肿瘤类型 (胶质瘤/脑膜瘤/垂体瘤/无肿瘤)
- **分割模式**: 定位肿瘤区域 (像素级分割)
- **联合分析模式**: 双模型同时输出分类 + 分割

**数据集**: BRISC 2025 | **支持的格式**: JPG/PNG
"""

css = """
.gradio-container { font-family: 'Microsoft YaHei', sans-serif; }
"""

# Gradio 6: css/theme 参数移入 launch()，Blocks 只保留 title
with gr.Blocks(title=title) as demo:
    gr.Markdown(f"# {title}")
    gr.Markdown(description)

    with gr.Tabs():
        # ========= 标签页1: 分类 =========
        with gr.TabItem("分类模式"):
            with gr.Row():
                with gr.Column(scale=1):
                    cls_input = gr.Image(type="pil", label="上传 MRI 图片", height=350)
                    with gr.Row():
                        cls_btn = gr.Button("开始分类", variant="primary", size="lg")
                        cls_clear = gr.Button("清除", size="lg")
                with gr.Column(scale=1):
                    cls_result = gr.Markdown(value="上传图片后点击「开始分类」", label="分类结果")
                    cls_plot = gr.Plot(label="各类别概率分布")

            cls_btn.click(
                fn=predict_classification,
                inputs=cls_input,
                outputs=[cls_result, cls_plot],
            )
            cls_clear.click(
                fn=lambda: (None, "上传图片后点击「开始分类」", None),
                inputs=[],
                outputs=[cls_input, cls_result, cls_plot],
            )

        # ========= 标签页2: 分割 =========
        with gr.TabItem("分割模式"):
            with gr.Row():
                with gr.Column(scale=1):
                    seg_input = gr.Image(type="pil", label="上传 MRI 图片", height=350)
                    with gr.Row():
                        seg_btn = gr.Button("开始分割", variant="primary", size="lg")
                        seg_clear = gr.Button("清除", size="lg")
                with gr.Column(scale=1):
                    seg_result = gr.Markdown(value="上传图片后点击「开始分割」", label="分割结果")
                    seg_gallery = gr.Gallery(label="分割可视化（点击图片可放大）", columns=3,
                                             object_fit='contain')
                    seg_info = gr.Textbox(label="分割统计", interactive=False)

            seg_btn.click(
                fn=predict_segmentation,
                inputs=seg_input,
                outputs=[seg_result, seg_gallery, seg_info],
            )
            seg_clear.click(
                fn=lambda: (None, "上传图片后点击「开始分割」", None, ""),
                inputs=[],
                outputs=[seg_input, seg_result, seg_gallery, seg_info],
            )

        # ========= 标签页3: 双模型联合分析 =========
        with gr.TabItem("联合分析 (分类+分割)"):
            with gr.Row():
                with gr.Column(scale=1):
                    combined_input = gr.Image(type="pil", label="上传 MRI 图片", height=350)
                    with gr.Row():
                        combined_btn = gr.Button("开始联合分析", variant="primary", size="lg")
                        combined_clear = gr.Button("清除", size="lg")
                with gr.Column(scale=1):
                    combined_result = gr.Markdown(
                        value="上传图片后点击「开始联合分析」", label="联合分析结果"
                    )
                    combined_gallery = gr.Gallery(label="联合可视化（点击图片可放大）",
                                                  columns=2, object_fit='contain')
                    combined_info = gr.Textbox(label="分析统计", interactive=False)

            combined_btn.click(
                fn=predict_combined,
                inputs=combined_input,
                outputs=[combined_result, combined_gallery, combined_info],
            )
            combined_clear.click(
                fn=lambda: (None, "上传图片后点击「开始联合分析」", None, ""),
                inputs=[],
                outputs=[combined_input, combined_result, combined_gallery, combined_info],
            )

    # ========= 示例图片 =========
    gr.Markdown("### 示例图片")
    example_dir = Path('./classification_task/test')
    examples = []
    for cls in CLASS_NAMES:
        cls_dir = example_dir / cls
        if cls_dir.exists():
            imgs = sorted(cls_dir.glob('*.jpg'))[:1]
            for img in imgs:
                examples.append([str(img)])

    gr.Examples(
        examples=examples[:8],
        inputs=cls_input,
        label="点击加载示例 (每个类别2张)",
    )


# ---------- 启动 ----------
if __name__ == '__main__':
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 7860
    print(f"启动 Gradio 界面，端口: {port}")
    print(f"可用模式: 分类 / 分割 / 联合分析")
    demo.launch(
        server_name='0.0.0.0',
        server_port=port,
        share=False,
        css=css,  # Gradio 6: css/theme 从 Blocks 构造移到 launch
        theme=gr.themes.Soft(),
    )
