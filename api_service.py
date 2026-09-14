"""
脑肿瘤分类 + 分割 REST API
基于 FastAPI 的推理服务（支持分类、分割、双模型联合分析）
"""

import io
import base64
import uvicorn
from contextlib import asynccontextmanager
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel

from classification.model import create_model
from segmentation.model import create_segmentation_model

# ---------- 配置 ----------
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary', 'no_tumor']
CLASS_LABELS_CN = {
    'glioma': '胶质瘤',
    'meningioma': '脑膜瘤',
    'pituitary': '垂体瘤',
    'no_tumor': '无肿瘤',
}

# ---------- 模型容器 ----------
model_holder = {
    'cls_model': None,    # 分类模型
    'seg_model': None,    # 分割模型
    'device': None,
}


def get_device():
    """安全检测可用设备"""
    import os
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    try:
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"  使用 GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device('cpu')
            print("  使用 CPU (CUDA 不可用)")
    except Exception as e:
        print(f"  CUDA 检测异常: {e}，回退到 CPU")
        device = torch.device('cpu')
    return device


def load_models():
    """加载所有可用的模型"""
    device = get_device()
    model_holder['device'] = device

    # 1. 分类模型 (EfficientNet-B0)
    cls_path = Path('classification/checkpoints/efficientnet_b0/best_model.pth')
    if cls_path.exists():
        model = create_model('efficientnet_b0', num_classes=4, pretrained=False)
        checkpoint = torch.load(cls_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        model_holder['cls_model'] = model
        print(f"分类模型加载完成，最佳准确率: {checkpoint.get('best_test_acc', 'N/A')}")
    else:
        print("警告: 分类模型未找到，请先训练")

    # 2. 分割模型：UNet-Lite32 轻量版（部署默认 Dice 0.8523 / 8.6MB）优先 →
    #    集成版（论文最终 Dice 0.8619，保留对照）→ FP16 单模型 → FP32 定稿
    #    注：SEG_MODEL 环境变量可强制指定 lite / ensemble / unet，便于 A/B 对照
    seg_candidates = [
        Path('deploy_models/seg_lite32_fp16.pt'),
        Path('deploy_models/seg_ensemble_fp16.pt'),
        Path('deploy_models/seg_unet_fp16.pt'),
        Path('segmentation/checkpoints/unet_bce_dice_b4/best_model.pth'),
    ]
    # SEG_MODEL=lite|ensemble|unet 可强制指定某件（默认取列表首个存在者：lite）
    import os as _os
    _force = _os.environ.get('SEG_MODEL')
    if _force:
        _names = {'lite': 'seg_lite32_fp16.pt', 'ensemble': 'seg_ensemble_fp16.pt',
                  'unet': 'seg_unet_fp16.pt'}
        _target = _names.get(_force.strip().lower())
        if _target:
            seg_candidates = [p for p in seg_candidates if p.name == _target]
            print(f"SEG_MODEL={_force.strip().lower()} → 强制加载 {_target}")
        else:
            print(f"SEG_MODEL 取值无效（{_force}），可选 lite/ensemble/unet，按默认顺序加载")
    seg_path = next((p for p in seg_candidates if p.exists()), None)
    if seg_path:
        checkpoint = torch.load(seg_path, map_location=device, weights_only=False)
        if 'state_dicts' in checkpoint:  # 三模型集成打包件：UNet+UNet-DS+AttUNet
            models = []
            for arch, sd in zip(checkpoint['archs'], checkpoint['state_dicts']):
                m = create_segmentation_model(arch, in_channels=3, out_channels=1)
                m.load_state_dict(sd)
                m.half().to(device).eval()
                models.append(m)
            model_holder['seg_model'] = models
            model_holder['seg_model_fp16'] = True
            dice = checkpoint.get('best_test_dice', 'N/A')
            print(f"分割模型加载完成（三模型集成版），Dice: {dice}")
        else:
            features = checkpoint.get('features') if isinstance(checkpoint, dict) else None
            model = create_segmentation_model('unet', in_channels=3, out_channels=1,
                                              features=features)
            is_fp16 = 'state_dict' in checkpoint  # FP16 量化版键名
            model.load_state_dict(checkpoint['state_dict' if is_fp16 else 'model_state_dict'])
            if is_fp16:
                model.half()
            model.to(device)
            model.eval()
            model_holder['seg_model'] = model
            model_holder['seg_model_fp16'] = is_fp16
            dice = checkpoint.get('best_test_dice_fp16', checkpoint.get('best_test_dice', 'N/A'))
            tag = 'UNet-Lite32 轻量版' if features else ('FP16 量化版' if is_fp16 else '')
            print(f"分割模型加载完成（{tag}），Dice: {dice}")
    else:
        print("提示: 分割模型未找到，请先导出 deploy_models/seg_ensemble_fp16.pt")



# 推理预处理
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ---------- 数据模型 ----------
class PredictionResult(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: dict
    class_index: int


class SegmentationResult(BaseModel):
    has_tumor: bool
    tumor_area_pixels: int
    tumor_area_ratio: float
    mask_base64: str  # Base64 encoded binary mask PNG


class CombinedAnalysisResult(BaseModel):
    """双模型联合分析结果：分类模型 + 分割模型独立运行"""
    # 分类结果
    predicted_class: str
    predicted_class_cn: str
    confidence: float
    probabilities: dict
    class_index: int
    # 分割结果
    has_tumor: bool
    tumor_area_pixels: int
    tumor_area_ratio: float
    mask_base64: str
    overlay_base64: str


# ---------- FastAPI 应用 ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield
    model_holder['cls_model'] = None
    model_holder['seg_model'] = None


app = FastAPI(
    title="脑肿瘤智能分析 API",
    description="BRISC 2025 数据集的分类 + 分割 + 双模型联合分析服务",
    version="2.0.0",
    lifespan=lifespan,
)


# ---------- 辅助函数 ----------
def _predict_classification(model, input_tensor):
    """Run classification and return results."""
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        predicted_idx = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_idx].item()
    return {
        'predicted_class': CLASS_NAMES[predicted_idx],
        'confidence': round(confidence, 6),
        'probabilities': {
            cls: round(prob.item(), 6)
            for cls, prob in zip(CLASS_NAMES, probabilities)
        },
        'class_index': predicted_idx,
    }


@torch.no_grad()
def _seg_prob_map(model, input_tensor):
    """分割概率图：三模型集成时 sigmoid 概率平均，单模型按 dtype 自适应"""
    if isinstance(model, list):
        x = input_tensor.half()
        p = None
        for m in model:
            out = m(x)
            if isinstance(out, list):
                out = out[-1]
            pi = torch.sigmoid(out.float())
            p = pi if p is None else p + pi
        return (p / len(model))[0, 0].cpu().numpy()
    if next(model.parameters()).dtype == torch.float16:
        input_tensor = input_tensor.half()
    output = model(input_tensor)
    if isinstance(output, list):
        output = output[-1]
    return torch.sigmoid(output).float()[0, 0].cpu().numpy()


@torch.no_grad()
def _predict_segmentation(model, input_tensor):
    """Run segmentation and return mask."""
    prob_map = _seg_prob_map(model, input_tensor)
    binary_mask = (prob_map > 0.5)
    return prob_map, binary_mask


def _mask_to_base64(mask_np):
    """Convert binary mask to base64 PNG."""
    mask_img = Image.fromarray((mask_np * 255).astype(np.uint8), mode='L')
    buf = io.BytesIO()
    mask_img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def _create_overlay_base64(image_np, prob_map):
    """Create overlay and return as base64."""
    from matplotlib.cm import jet
    colored_mask = jet(prob_map)[:, :, :3]
    overlay = 0.6 * image_np / 255.0 + 0.4 * colored_mask
    overlay = (overlay / overlay.max() * 255).astype(np.uint8)
    overlay_img = Image.fromarray(overlay)
    buf = io.BytesIO()
    overlay_img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def _transform_image(file):
    """Read uploaded file and apply inference transform."""
    contents = file.file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    input_tensor = inference_transform(image).unsqueeze(0).to(model_holder['device'])
    return image, input_tensor


# ---------- 根路径 ----------
@app.get("/")
async def root():
    return {
        "service": "脑肿瘤智能分析 API",
        "version": "2.0.0",
        "models": {
            "classification": model_holder['cls_model'] is not None,
            "segmentation": model_holder['seg_model'] is not None,
        },
        "device": str(model_holder['device']),
        "endpoints": {
            "GET  /": "API 信息",
            "GET  /health": "健康检查",
            "POST /predict/cls": "分类预测",
            "POST /predict/seg": "分割预测",
            "POST /predict/combined": "双模型联合分析",
            "GET  /model/info": "模型信息",
        },
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "classification_loaded": model_holder['cls_model'] is not None,
        "segmentation_loaded": model_holder['seg_model'] is not None,
    }


# ---------- 1. 分类端点 ----------
@app.post("/predict/cls", response_model=PredictionResult)
async def predict_classification(file: UploadFile = File(...)):
    """上传 MRI 图片进行分类预测"""
    if model_holder['cls_model'] is None:
        raise HTTPException(status_code=503, detail="分类模型未加载")

    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="请上传图片文件 (JPEG/PNG)")

    try:
        _, input_tensor = _transform_image(file)
        result = _predict_classification(model_holder['cls_model'], input_tensor)
        return PredictionResult(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"推理失败: {str(e)}")


# ---------- 2. 分割端点 ----------
class SegmentationResponse(BaseModel):
    has_tumor: bool
    tumor_area_pixels: int
    tumor_area_ratio: float
    mask_base64: str


@app.post("/predict/seg", response_model=SegmentationResponse)
async def predict_segmentation(file: UploadFile = File(...)):
    """上传 MRI 图片进行肿瘤区域分割"""
    if model_holder['seg_model'] is None:
        raise HTTPException(status_code=503, detail="分割模型未加载")

    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="请上传图片文件 (JPEG/PNG)")

    try:
        image, input_tensor = _transform_image(file)
        prob_map, binary_mask = _predict_segmentation(
            model_holder['seg_model'], input_tensor
        )

        tumor_pixels = int(binary_mask.sum())
        tumor_ratio = float(tumor_pixels / binary_mask.size)
        mask_b64 = _mask_to_base64(binary_mask)

        return SegmentationResponse(
            has_tumor=tumor_pixels > 0,
            tumor_area_pixels=tumor_pixels,
            tumor_area_ratio=round(tumor_ratio, 6),
            mask_base64=mask_b64,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"分割失败: {str(e)}")



# ---------- 3. 双模型联合分析端点（分类模型+分割模型独立运行） ----------
@app.post("/predict/combined", response_model=CombinedAnalysisResult)
async def predict_combined(file: UploadFile = File(...)):
    """上传 MRI 图片，同时运行分类模型和分割模型，返回联合结果"""
    if model_holder['cls_model'] is None:
        raise HTTPException(status_code=503, detail="分类模型未加载")
    if model_holder['seg_model'] is None:
        raise HTTPException(status_code=503, detail="分割模型未加载")

    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="请上传图片文件 (JPEG/PNG)")

    try:
        image, input_tensor = _transform_image(file)

        # 同时运行两个模型
        with torch.no_grad():
            # 1. 分类
            cls_logits = model_holder['cls_model'](input_tensor)
            probabilities = torch.softmax(cls_logits, dim=1)[0]
            predicted_idx = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_idx].item()

            # 2. 分割（集成版概率平均 / 单模型 dtype 自适应）
            prob_map = _seg_prob_map(model_holder['seg_model'], input_tensor)

        binary_mask = (prob_map > 0.5)
        tumor_pixels = int(binary_mask.sum())
        tumor_ratio = float(tumor_pixels / binary_mask.size)

        mask_b64 = _mask_to_base64(binary_mask)

        image_np = np.array(image.resize((224, 224)))
        overlay_b64 = _create_overlay_base64(image_np, prob_map)

        return CombinedAnalysisResult(
            predicted_class=CLASS_NAMES[predicted_idx],
            predicted_class_cn=CLASS_LABELS_CN[CLASS_NAMES[predicted_idx]],
            confidence=round(confidence, 6),
            probabilities={
                cls: round(prob.item(), 6)
                for cls, prob in zip(CLASS_NAMES, probabilities)
            },
            class_index=predicted_idx,
            has_tumor=tumor_pixels > 0,
            tumor_area_pixels=tumor_pixels,
            tumor_area_ratio=round(tumor_ratio, 6),
            mask_base64=mask_b64,
            overlay_base64=overlay_b64,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"联合分析失败: {str(e)}")


# ---------- 5. 批量分类端点 ----------
@app.post("/predict/cls/batch")
async def predict_classification_batch(files: list[UploadFile] = File(...)):
    """批量分类预测"""
    if model_holder['cls_model'] is None:
        raise HTTPException(status_code=503, detail="分类模型未加载")

    results = []
    for file in files:
        try:
            _, input_tensor = _transform_image(file)
            result = _predict_classification(model_holder['cls_model'], input_tensor)
            results.append(result)
        except Exception:
            results.append({
                'predicted_class': 'error',
                'confidence': 0.0,
                'probabilities': {cls: 0.0 for cls in CLASS_NAMES},
                'class_index': -1,
            })

    return {"predictions": results, "total": len(results)}


# ---------- 模型信息 ----------
@app.get("/model/info")
async def model_info():
    """获取所有模型信息"""
    info = {
        "device": str(model_holder['device']),
        "classes": CLASS_NAMES,
        "num_classes": len(CLASS_NAMES),
    }

    for model_type, model in [
        ('classification', model_holder['cls_model']),
        ('segmentation', model_holder['seg_model']),
    ]:
        if model is not None:
            # 集成版 seg_model 为模型列表（SEG_MODEL=ensemble 时）
            if isinstance(model, list):
                total_params = sum(
                    sum(p.numel() for p in m.parameters()) for m in model)
                trainable_params = sum(
                    sum(p.numel() for p in m.parameters() if p.requires_grad)
                    for m in model)
            else:
                total_params = sum(p.numel() for p in model.parameters())
                trainable_params = sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                )
            info[model_type] = {
                "loaded": True,
                "total_parameters": total_params,
                "trainable_parameters": trainable_params,
            }
        else:
            info[model_type] = {"loaded": False}

    return info


# ---------- 启动入口 ----------
if __name__ == '__main__':
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"启动 API 服务，端口: {port}")
    print(f"可用端点:")
    print(f"  分类:     http://localhost:{port}/predict/cls")
    print(f"  分割:     http://localhost:{port}/predict/seg")
    print(f"  联合(双模型): http://localhost:{port}/predict/combined")
    print(f"  API文档:  http://localhost:{port}/docs")
    uvicorn.run(app, host='0.0.0.0', port=port)
