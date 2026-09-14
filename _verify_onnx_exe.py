"""验证 exe onnx（分类+分割）与原始 .pt 模型输出一致性（抽样测试图）。"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort
import torch
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).parent
DEPLOY = ROOT / 'deploy_models'
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ---------- 分类：onnx vs eff-b0 checkpoint ----------
from classification.model import create_model
cls_pt = create_model('efficientnet_b0', num_classes=4, pretrained=False).eval()
_ck = torch.load(ROOT / 'classification/checkpoints/efficientnet_b0/best_model.pth',
                 map_location='cpu', weights_only=False)
cls_pt.load_state_dict(_ck['model_state_dict'])

ort_cls = ort.InferenceSession(str(DEPLOY / 'exe_cls_efficientnet_b0.onnx'),
                               providers=['CPUExecutionProvider'])
cls_imgs = sorted((ROOT / 'classification_task/test').glob('*/brisc2025_test_*.jpg'))[:60]

cls_diff, cls_match = [], 0
for p in cls_imgs:
    img = Image.open(p).convert('RGB')
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        pt_out = cls_pt(x).numpy()
    onnx_out = ort_cls.run(['output'], {'input': x.numpy()})[0]
    cls_diff.append(np.abs(pt_out - onnx_out).max())
    cls_match += int(np.argmax(pt_out) == np.argmax(onnx_out))
print(f"[分类] {len(cls_imgs)} 张: logits 最大差 {max(cls_diff):.2e} | "
      f"argmax 一致 {cls_match}/{len(cls_imgs)}")

# ---------- 分割：onnx vs UNet-Lite32 .pt ----------
from segmentation.model import UNet
seg_pt = torch.load(DEPLOY / 'seg_lite32_fp16.pt', map_location='cpu', weights_only=False)
feat = list(seg_pt.get('features', [32, 64, 128, 256, 512]))
m = UNet(in_channels=3, out_channels=1, features=feat)
sd = {k: (v.float() if torch.is_floating_point(v) else v)
      for k, v in seg_pt['state_dict'].items()}
m.load_state_dict(sd)
m.eval()

ort_seg = ort.InferenceSession(str(DEPLOY / 'exe_seg_lite32.onnx'),
                               providers=['CPUExecutionProvider'])
seg_imgs = sorted((ROOT / 'segmentation_task/test/images').glob('*.jpg'))[:40]

seg_dice, seg_diff = [], []
for p in seg_imgs:
    img = Image.open(p).convert('RGB')
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        pt_logit = m(x).numpy()
    onnx_logit = ort_seg.run(['output'], {'input': x.numpy()})[0]
    pt_p = 1.0 / (1.0 + np.exp(-pt_logit))
    on_p = 1.0 / (1.0 + np.exp(-onnx_logit))
    seg_diff.append(np.abs(pt_p - on_p).max())
    # onnx vs pt 的 mask dice（0.5 阈值）
    a, b = pt_p > 0.5, on_p > 0.5
    inter = (a & b).sum(); union = a.sum() + b.sum()
    seg_dice.append(2 * inter / max(union, 1))
print(f"[分割] {len(seg_imgs)} 张: 概率图最大差 {max(seg_diff):.2e} | "
      f"mask Dice(onnx vs pt) 均值 {np.mean(seg_dice):.5f}")

# ---------- 单张 CPU 延迟 ----------
import time
x = np.random.randn(1, 3, 224, 224).astype(np.float32)
for name, sess, fn in [('分类', ort_cls, lambda: ort_cls.run(['output'], {'input': x})),
                       ('分割', ort_seg, lambda: ort_seg.run(['output'], {'input': x}))]:
    fn()  # warmup
    ts = []
    for _ in range(10):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000)
    print(f"[延迟] {name} CPU 平均 {np.mean(ts):.1f} ms")
