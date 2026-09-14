"""
脑肿瘤 MRI 批处理分析器（单文件 exe / python 双模式）
====================================================
对 MRI 图片执行 分类（EfficientNet-B0, 4 类）+ 分割（UNet-Lite32, 肿瘤区域），
输出每张图的标注结果图 + 掩膜 PNG + CSV 汇总表。

依赖仅 onnxruntime / numpy / Pillow（无 torch / 无 matplotlib，exe 体积最小化）。

用法：
    1) 直接拖拽图片或文件夹到 exe 图标上（批量处理）
    2) 命令行：
       BrainTumorAnalyzer.exe 图1.jpg 图2.png [--out 输出目录]
       BrainTumorAnalyzer.exe 某文件夹 [--out 输出目录]
    3) 双击 exe → 按提示输入路径
    --no-pause 处理完不等待按键（脚本/CI 用）
"""
import argparse
import csv
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

# ---------------- 常量与模型定位 ----------------
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary', 'no_tumor']
CLASS_CN = {'glioma': '胶质瘤', 'meningioma': '脑膜瘤',
            'pituitary': '垂体瘤', 'no_tumor': '无肿瘤'}
IMG_SUFFIX = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

NORM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
NORM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def resource_dir() -> Path:
    """打包后模型解压在 sys._MEIPASS/models；开发时回退项目 deploy_models。"""
    if getattr(sys, 'frozen', False):          # PyInstaller 单文件
        base = Path(sys._MEIPASS)
        models = base / 'models'
        if models.exists():
            return models
        return base
    # 开发模式：脚本所在目录的 deploy_models
    return Path(__file__).resolve().parent / 'deploy_models'


def load_sessions():
    """加载两个 ONNX 会话（纯 CPU）。返回 (cls_sess, seg_sess)。"""
    d = resource_dir()
    cls_path = d / 'exe_cls_efficientnet_b0.onnx'
    seg_path = d / 'exe_seg_lite32.onnx'
    if not cls_path.exists():
        raise FileNotFoundError(f'未找到模型 {cls_path}，请确认与 exe 配套分发')
    if not seg_path.exists():
        raise FileNotFoundError(f'未找到模型 {seg_path}')
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
    providers = ['CPUExecutionProvider']
    cls_sess = ort.InferenceSession(str(cls_path), so, providers=providers)
    seg_sess = ort.InferenceSession(str(seg_path), so, providers=providers)
    return cls_sess, seg_sess


# ---------------- 图像预处理 ----------------
def preprocess(img: Image.Image) -> np.ndarray:
    """与训练一致: Resize(224,224) → 归一化 [0,1] → ImageNet mean/std → CHW float32。"""
    img = img.convert('RGB').resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - NORM_MEAN) / NORM_STD
    return arr.transpose(2, 0, 1)[None, ...]  # 1,3,224,224


# ---------------- 推理 ----------------
def run_classification(sess, x: np.ndarray):
    logits = sess.run(['output'], {'input': x})[0][0]           # 4
    e = np.exp(logits - logits.max())
    prob = e / e.sum()
    idx = int(np.argmax(prob))
    return CLASS_NAMES[idx], float(prob[idx]), {c: float(p) for c, p in zip(CLASS_NAMES, prob)}


def run_segmentation(sess, x: np.ndarray):
    logits = sess.run(['output'], {'input': x})[0][0, 0]         # 224,224
    prob = 1.0 / (1.0 + np.exp(-logits))
    return prob


# ---------------- 可视化（纯 PIL，不依赖 matplotlib） ----------------
def load_cn_font(size: int):
    for name in ['msyh.ttc', 'msyhbd.ttc', 'simhei.ttf', 'simsun.ttc', 'arial.ttf']:
        for fd in [Path('C:/Windows/Fonts'), Path('C:/WINNT/Fonts')]:
            p = fd / name
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size)
                except Exception:
                    continue
    return ImageFont.load_default()


def colormap_hot(v: np.ndarray) -> np.ndarray:
    """简单 hot colormap: 黑→红→黄→白（等效 matplotlib 'hot' 的线性逼近）。"""
    v = np.clip(v, 0.0, 1.0)
    r = np.clip(v * 3.0, 0, 1)
    g = np.clip(v * 3.0 - 1.0, 0, 1)
    b = np.clip(v * 3.0 - 2.0, 0, 1)
    return np.stack([r, g, b], axis=-1)


def make_figure(img: Image.Image, prob: np.ndarray, mask: np.ndarray,
                cls_name: str, conf: float, probs: dict,
                area_px: int, ratio: float, seg_ms: float, cls_ms: float) -> Image.Image:
    """拼三栏图：原图 | 概率热图 | 二值掩膜叠加，顶部附分类信息文字。"""
    font_title = load_cn_font(22)
    font_note = load_cn_font(18)
    w, h = img.size
    thumb = img.resize((w, h), Image.BILINEAR)

    # 概率热图
    hot = (colormap_hot(prob) * 255).astype(np.uint8)
    heat = Image.fromarray(hot).resize((w, h), Image.BILINEAR)

    # 原图 + 红色半透明掩膜
    base = np.asarray(thumb.convert('RGB'), dtype=np.float32).copy()
    m = mask.astype(np.float32)
    base[..., 0] = base[..., 0] * (1 - 0.55 * m) + 255 * 0.55 * m   # 红通道增强
    base[..., 1] = base[..., 1] * (1 - 0.55 * m)
    base[..., 2] = base[..., 2] * (1 - 0.55 * m)
    overlay = Image.fromarray(base.astype(np.uint8))

    cell_w, cell_h = w + 4, h + 4
    canvas = Image.new('RGB', (cell_w * 3 + 8, cell_h + 52), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    for i, im in enumerate([thumb, heat, overlay]):
        canvas.paste(im, (4 + i * cell_w, 52))
    for i, label in enumerate(['原图 Original', '肿瘤概率图 Probability', '分割叠加 Overlay']):
        tw = draw.textlength(label, font=font_note)
        draw.text((4 + i * cell_w + (cell_w - tw) / 2, 56 + cell_h), label,
                  fill=(60, 60, 60), font=font_note)

    conf_pct = conf * 100
    ratio_pct = ratio * 100
    title = (f'分类: {CLASS_CN.get(cls_name, cls_name)} {conf_pct:.1f}%    '
             f'肿瘤占比: {ratio_pct:.2f}%    像素: {area_px}    '
             f'耗时: 分类 {cls_ms:.0f}ms + 分割 {seg_ms:.0f}ms')
    draw.text((10, 10), title, fill=(20, 20, 20), font=font_title)
    return canvas


# ---------------- 主流程 ----------------
def collect_images(paths) -> list:
    """收集文件/目录中的所有图片（目录递归）。"""
    out, seen = [], set()
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for f in sorted(p.rglob('*')):
                if f.suffix.lower() in IMG_SUFFIX and f.is_file() and f.resolve() not in seen:
                    seen.add(f.resolve())
                    out.append(f)
        elif p.is_file() and p.suffix.lower() in IMG_SUFFIX:
            if p.resolve() not in seen:
                seen.add(p.resolve())
                out.append(p)
        else:
            print(f'  [跳过] 非图片或不存在: {raw}')
    return out


def process_one(cls_sess, seg_sess, img_path: Path, out_dir: Path) -> dict:
    img = Image.open(img_path).convert('RGB')
    x = preprocess(img)

    t0 = time.perf_counter()
    cls_name, conf, probs = run_classification(cls_sess, x)
    cls_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    prob = run_segmentation(seg_sess, x)
    seg_ms = (time.perf_counter() - t1) * 1000

    # 掩膜恢复原图尺寸（最近邻保持锐利）
    ow, oh = img.size
    mask_small = prob > 0.5
    mask_img = Image.fromarray((mask_small * 255).astype(np.uint8)).resize((ow, oh), Image.NEAREST)
    mask = np.asarray(mask_img) > 127
    area_px = int(mask.sum())
    ratio = area_px / (ow * oh)

    # 输出文件
    stem = img_path.stem
    mask_img.save(out_dir / f'{stem}_mask.png')
    prob_big = np.asarray(Image.fromarray((np.clip(prob, 0, 1) * 255).astype(np.uint8))
                          .resize((ow, oh), Image.BILINEAR)) / 255.0
    fig = make_figure(img, prob_big, mask, cls_name, conf, probs,
                      area_px, ratio, seg_ms, cls_ms)
    fig.save(out_dir / f'{stem}_result.png', quality=92)

    return {
        'file': img_path.name,
        'predicted_class': cls_name,
        'predicted_class_cn': CLASS_CN.get(cls_name, cls_name),
        'confidence': round(conf, 4),
        'p_glioma': round(probs['glioma'], 4),
        'p_meningioma': round(probs['meningioma'], 4),
        'p_pituitary': round(probs['pituitary'], 4),
        'p_no_tumor': round(probs['no_tumor'], 4),
        'has_tumor': area_px > 0,
        'tumor_area_px': area_px,
        'tumor_ratio': round(ratio, 5),
        'cls_ms': round(cls_ms, 1),
        'seg_ms': round(seg_ms, 1),
    }


def main():
    parser = argparse.ArgumentParser(
        prog='BrainTumorAnalyzer',
        description='脑肿瘤 MRI 批处理分析（分类 + 分割），支持拖拽图片/文件夹',
        add_help=True)
    parser.add_argument('paths', nargs='*', help='图片文件或目录（可多个），也支持拖拽到 exe')
    parser.add_argument('--out', default=None, help='输出目录（默认：图片旁/analysis_时间戳）')
    parser.add_argument('--no-pause', action='store_true', help='处理完不等待按键')
    args = parser.parse_args()

    print('=' * 62)
    print(' 脑肿瘤 MRI 智能分析（分类 EfficientNet-B0 + 分割 UNet-Lite32）')
    print(' 纯 CPU 推理 · onnxruntime')
    print('=' * 62)

    # 无路径 → 交互输入
    paths = list(args.paths)
    if not paths:
        try:
            raw = input('请拖入图片/文件夹路径后回车（可多个，空格分隔）:\n> ').strip()
        except EOFError:
            raw = ''
        if not raw:
            print('未提供路径，退出。')
            return
        paths = [p.strip('"') for p in raw.replace('，', ' ').split() if p.strip('"')]

    images = collect_images(paths)
    if not images:
        print('未找到可处理的图片（支持 jpg/png/bmp/tif）。')
        return

    # 输出目录：--out 指定则直接用；否则当前目录 analysis_时间戳
    if args.out:
        out_dir = Path(args.out)
    else:
        out_dir = Path.cwd() / ('analysis_' + time.strftime('%Y%m%d_%H%M%S'))
    out_dir.mkdir(parents=True, exist_ok=True)

    # 加载模型
    try:
        cls_sess, seg_sess = load_sessions()
    except FileNotFoundError as e:
        print(f'[错误] {e}')
        return
    print(f'模型加载完成 | 共 {len(images)} 张图片 → 输出: {out_dir}')

    # 处理
    rows = []
    t_start = time.perf_counter()
    for i, img_path in enumerate(images, 1):
        try:
            row = process_one(cls_sess, seg_sess, img_path, out_dir)
            rows.append(row)
            flag = '有肿瘤' if row['has_tumor'] else '无肿瘤'
            print(f'  [{i}/{len(images)}] {row["file"]}: '
                  f'{row["predicted_class_cn"]} {row["confidence"]:.1%} | {flag} '
                  f'占比{row["tumor_ratio"]:.2%} | {row["cls_ms"]:.0f}+{row["seg_ms"]:.0f}ms')
        except Exception as e:
            print(f'  [{i}/{len(images)}] {img_path.name}: 处理失败 - {e}')

    elapsed = time.perf_counter() - t_start
    print('-' * 62)
    if rows:
        csv_path = out_dir / 'summary.csv'
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        n_tumor = sum(r['has_tumor'] for r in rows)
        n_cls = sum(1 for r in rows if r['predicted_class'] != 'no_tumor')
        print(f'完成 {len(rows)}/{len(images)} 张，用时 {elapsed:.1f}s '
              f'({elapsed / max(len(rows), 1):.2f}s/张)')
        print(f'检出肿瘤: {n_tumor} 张 | 分类非正常(有瘤类): {n_cls} 张')
        print(f'结果目录: {out_dir}  （每张图生成 *_result.png 三栏图 + *_mask.png，汇总见 summary.csv）')
    if not args.no_pause:
        try:
            input('按回车键退出...')
        except EOFError:
            pass


if __name__ == '__main__':
    main()
