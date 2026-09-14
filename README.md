# BRISC 2025 — Brain Tumor MRI Dataset

> **BRISC** (BRain tumor Image Segmentation & Classification) — a curated, expert-annotated T1 MRI dataset for multi-class brain tumor classification and pixel-wise segmentation.

[ArXiv preprint (Fateh et al., 2025)](https://arxiv.org/abs/2506.14318)

---

## 🚀 Overview

BRISC is designed to address common shortcomings in existing public brain MRI collections (e.g., class imbalance, limited tumor types, and annotation inconsistency). It provides high-quality, physician-validated pixel-level masks and a balanced multi-class classification split, suitable for benchmarking segmentation and classification algorithms as well as multi-task learning research.

**Highlights**
- 6,000 T1-weighted MRI slices (5,000 train / 1,000 test)
- Four classes: **Glioma**, **Meningioma**, **Pituitary Tumor**, **No Tumor**
- Pixel-wise segmentation masks reviewed by radiologists
- Slices from three anatomical planes: **Axial**, **Coronal**, **Sagittal**
- Clean, stratified train/test splits and aligned image–mask filenames

---

## 📦 Dataset structure

```
BRISC2025/
├─ classification_task/
│  ├─ glioma/
│  │  ├─ brisc2025_train_00001_gl_ax_t1.jpg
│  │  └─ ...
│  ├─ meningioma/
│  ├─ pituitary/
│  └─ no_tumor/
├─ segmentation_task/
│  ├─ images/
│  │  ├─ brisc2025_train_00001_gl_ax_t1.jpg
│  │  └─ ...
│  └─ masks/
│     ├─ brisc2025_train_00001_gl_ax_t1.png
│     └─ ...
├─ manifest.json
├─ manifest.csv
├─ manifest.json.sha256
├─ manifest.csv.sha256
└─ README.md
```

**Notes:**
- Classification folders contain image-level labels suitable for standard image classification pipelines.
- Segmentation folders contain paired MRI `images/` and corresponding binary `masks/`.
- Image and mask filenames are identical except for file extension (images: `.jpg`, masks: `.png`).
- All images are T1-weighted slices.

---

## 🏷 File naming convention

Filenames follow a consistent pattern to make parsing straightforward:

```
brisc2025_<split>_<index>_<tumor>_<view>_<sequence>.<ext>
```

- `prefix` — `brisc2025`
- `split` — `train` or `test`
- `index` — zero-padded image number (e.g. `00010`)
- `tumor` — `gl` (glioma), `me` (meningioma), `pi` (pituitary), `nt` (no tumor)
- `view` — `ax` (axial), `co` (coronal), `sa` (sagittal)
- `sequence` — `t1` (T1-weighted)

**Example image filename:** `brisc2025_test_00010_gl_ax_t1.jpg`  
**Corresponding mask filename:** `brisc2025_test_00010_gl_ax_t1.png` (same basename, different extension)

---

## 📊 Dataset statistics

- **Total samples:** 6,000 (5,000 train / 1,000 test)
- **Classes:** 4 (balanced distribution across train/test)
- **Planes:** Axial / Coronal / Sagittal (balanced representation)
- **Imaging modality:** T1-weighted MRI
- **Annotation quality:** Reviewed and corrected by medical experts

---

## 📄 Citation

If you use BRISC in your work, please cite:

```bibtex
@article{fateh2025brisc,
  title={Brisc: Annotated dataset for brain tumor segmentation and classification with swin-hafnet},
  author={Fateh, Amirreza and Rezvani, Yasin and Moayedi, Sara and Rezvani, Sadjad and Fateh, Fatemeh and Fateh, Mansoor and Abolghasemi, Vahid},
  journal={arXiv preprint arXiv:2506.14318},
  year={2025}
}
```

---

## 🤝 Acknowledgments

Thanks to the collaborating radiologists and physicians for expert annotation and review.

---

## 🔗 References & inspirations

This dataset drew design and organizational inspiration from widely used brain tumor imaging datasets (e.g., BraTS, Figshare datasets, Kaggle collections). See the project paper for full details and evaluation results.

---

## 单文件 exe 交付（BrainTumorAnalyzer）

> 本部分为毕业设计交付使用说明（面向答辩演示，无需安装 Python/torch）。

`dist/BrainTumorAnalyzer.exe`（55.8 MB，单文件）内置两枚 ONNX 模型：**分类 EfficientNet-B0**（4 类：胶质瘤/脑膜瘤/垂体瘤/无肿瘤）与 **分割 UNet-Lite32**（肿瘤区域），由纯 CPU onnxruntime 推理，目标机器无需任何 Python 环境与显卡。

### 三种使用方式

**方式一：拖拽**（推荐，最省事）
将一张或多张 MRI 图片、或整个文件夹，直接拖到 exe 图标上松开即可，程序自动批量处理目录内全部图片（jpg/png/bmp/tif）。

**方式二：命令行参数**（批处理/脚本调用）
```
BrainTumorAnalyzer.exe 图1.jpg 图2.png [--out 输出目录] [--no-pause]
BrainTumorAnalyzer.exe 某文件夹 [--out 输出目录]
```
- `--out 目录`：指定结果输出位置（不填则输出到当前目录 `analysis_时间戳` 文件夹）
- `--no-pause`：处理完不等待按键立即退出（自动化/脚本用；不加则结束时提示“按回车键退出”，便于双击演示后查看）

**方式三：双击交互**
双击 exe → 按提示拖入/粘贴图片或文件夹路径后回车（多个路径用空格分隔）→ 等待处理完成。

### 输出结果（analysis_时间戳 目录）
每张图生成 3 类产物：

| 文件 | 含义 |
|---|---|
| `*_result.png` | **三栏结果图**：原图｜肿瘤概率热图｜分割叠加（红色标出肿瘤区域），顶部中文标注分类结果、置信度、肿瘤占比与耗时，可直接用于演示/论文附图 |
| `*_mask.png` | 肿瘤**二值掩膜**（白 = 肿瘤像素，恢复原图尺寸） |
| `summary.csv` | 全批**汇总表**（文件、预测类别、4 类概率、有无肿瘤、肿瘤像素数/占比、耗时），UTF-8 编码，双击用 Excel/WPS 直接打开不乱码 |

处理速度：纯 CPU 约 0.1~0.2 s/张。

### 更换模型权重后如何重建 exe
若重新训练/量化了模型，重建步骤如下（前提：已安装 Python 3.10+，且系统存在联网可用的 pip）：
```
python _export_onnx_exe.py   # 1) 从定稿 checkpoint 重新导出并合并内嵌 onnx
                            #    （覆盖 deploy_models/exe_cls_efficientnet_b0.onnx、exe_seg_lite32.onnx）
./build_exe.ps1             # 2) 构建脚本：自动创建干净环境并执行 PyInstaller 单文件打包
                            #    产物仍为 dist/BrainTumorAnalyzer.exe
```
仅改代码不改权重时可跳过第 1 步。

### 注意事项
- **首次启动较慢属正常**：单文件 exe 每次运行需先在临时目录自解压内置模型（约 34 MB），首屏需等待数秒；处理速度不受影响。
- **杀毒软件可能误报**：PyInstaller 单文件自解压形态偶被 Windows Defender/第三方杀软拦截，属常见误报；添加信任后即可运行，或直接运行 `build_exe.ps1` 自行构建（源码均在仓库内，可审计）。
- exe 内部模型与论文实验设置一致（分割为轻量 UNet-Lite32，FP16 量化后 Dice 0.8523），可作为系统演示的稳定版本。

---


