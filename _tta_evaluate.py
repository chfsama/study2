"""
TTA（测试时增强）评估：对测试集每张图做多种几何变换，平均概率后取 argmax。
对比 无TTA vs 5次TTA（原图+翻转+旋转），并给出教师 B0 tuned 的 TTA 上限参考。

用法:
    python _tta_evaluate.py [--tta 5] [--model efficientnet_deepsa|efficientnet_b0] [--width-mult 0.75] [--depth-mult 0.75]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, r'C:\Users\25166\Desktop\毕业设计')

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from classification.model import create_model
from classification.dataset import BrainTumorDataset

ROOT = Path(r'C:\Users\25166\Desktop\毕业设计')
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary', 'no_tumor']

# 基础预处理（先 Resize，再 TTA 变换，最后 ToTensor + Normalize）
resize = transforms.Resize((224, 224))
to_tensor = transforms.ToTensor()
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# TTA 变换集（对 PIL 图像操作，医学合理：翻转=左右对称，旋转=摆位差异）
TTA_TRANSFORMS = {
    'no_tta': [lambda img: img],
    'tta5': [
        lambda img: img,                                        # 原图
        transforms.RandomHorizontalFlip(p=1.0),                 # 水平翻转
        transforms.RandomRotation(degrees=(10, 10)),            # 旋转 +10°
        transforms.RandomRotation(degrees=(-10, -10)),          # 旋转 -10°
        transforms.Compose([transforms.RandomHorizontalFlip(p=1.0),
                            transforms.RandomRotation(degrees=(10, 10))]),  # 翻转+旋转
    ],
}


@torch.no_grad()
def tta_predict(model, image, tta_list, device):
    """对单张 PIL 图像做 TTA 预测，返回平均概率。"""
    probs = []
    for t in tta_list:
        img = resize(t(image))
        x = normalize(to_tensor(img)).unsqueeze(0).to(device)
        p = F.softmax(model(x), dim=1).cpu()
        probs.append(p)
    return torch.stack(probs).mean(0)[0]


def evaluate(model, ckpt_path, width_mult, depth_mult, tta_name, tta_list, device, label=''):
    """加载模型并评估测试集，返回 (accuracy, errors)。"""
    model = create_model(model, num_classes=4, width_mult=width_mult, depth_mult=depth_mult)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    print(f'  [{label}] 模型加载: {Path(ckpt_path).name}')

    ds = BrainTumorDataset(root_dir=str(ROOT), split='test')
    correct = 0
    errors = []
    for i, s in enumerate(ds.samples):
        img = Image.open(s['path']).convert('RGB')
        probs = tta_predict(model, img, tta_list, device)
        pred = probs.argmax().item()
        if pred == s['label']:
            correct += 1
        else:
            errors.append((Path(s['path']).name, s['label'], pred, probs.max().item()))
    acc = correct / len(ds.samples)
    print(f'  [{label}] TTA={tta_name}: 准确率 {acc:.4f} ({len(ds.samples)-correct} 错 / {len(ds.samples)})')
    return acc, errors


def main():
    parser = argparse.ArgumentParser(description='TTA 测试时增强评估')
    parser.add_argument('--tta', default='tta5', choices=['no_tta', 'tta5'])
    parser.add_argument('--model', default='efficientnet_deepsa')
    parser.add_argument('--width-mult', type=float, default=0.75)
    parser.add_argument('--depth-mult', type=float, default=0.75)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    tta_list = TTA_TRANSFORMS[args.tta]

    # 学生 deepsa（预训练初始化版）
    student_ckpt = ROOT / f'classification/checkpoints/efficientnet_deepsa_w{args.width_mult}_d{args.depth_mult}_distill_T6.0_a0.5_cw0.0/best_model.pth'
    acc_s, err_s = evaluate(args.model, student_ckpt, args.width_mult, args.depth_mult,
                            args.tta, tta_list, device, label='学生 deepsa')

    # 教师 B0 tuned（上限参考）
    teacher_ckpt = ROOT / 'classification/checkpoints/efficientnet_b0_tuned/best_model.pth'
    acc_t, err_t = evaluate('efficientnet_b0', teacher_ckpt, 1.0, 1.0,
                            args.tta, tta_list, device, label='教师 B0 tuned')

    # 对比错误样本
    if args.tta == 'tta5':
        print('\n=== 学生 TTA 后错误样本 ===')
        for name, t, p, c in sorted(err_s, key=lambda x: x[3]):
            print(f'  {name}  真实={CLASS_NAMES[t]:<10} 预测={CLASS_NAMES[p]:<10} 置信={c:.4f}')
        # 教师也错的交集
        teacher_err_names = {e[0] for e in err_t}
        student_err_names = {e[0] for e in err_s}
        overlap = student_err_names & teacher_err_names
        print(f'\n学生错 {len(err_s)} 张, 教师错 {len(err_t)} 张')
        print(f'两者都错的交集: {len(overlap)} 张 ({overlap if len(overlap) <= 8 else "..."})')
        print(f'=> 学生独错 {len(student_err_names - teacher_err_names)} 张（TTA 后仍可被教师纠正的）')


if __name__ == '__main__':
    main()
