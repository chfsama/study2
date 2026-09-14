# batch_evaluate.py
# 批量评估分类 / 分割模型
# 评估指标对齐参考文献常用指标:
#   Accuracy / Precision / Recall / F1-Score / Specificity / ROC-AUC / Kappa / Error Rate
import json
import numpy as np
from pathlib import Path
from collections import OrderedDict
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, cohen_kappa_score,
)
from sklearn.preprocessing import label_binarize
from predict import BrainTumorPredictor, SegmentationPredictor

CLASS_NAMES = ['glioma', 'meningioma', 'pituitary', 'no_tumor']


def compute_extended_metrics(y_true, y_pred, y_prob, labels=CLASS_NAMES):
    """
    计算扩展评估指标（分类任务）。

    Args:
        y_true: 真实类别名列表
        y_pred: 预测类别名列表
        y_prob: 预测概率矩阵 (N x C)，按 labels 顺序
        labels: 类别名列表

    Returns:
        (metrics dict, confusion matrix)
    """
    y_true_idx = [labels.index(t) for t in y_true]
    y_pred_idx = [labels.index(p) for p in y_pred]
    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=range(len(labels)))

    # 每类特异性 Specificity = TN / (TN + FP)
    specificities = []
    for i in range(len(labels)):
        tn = cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        specificities.append(tn / (tn + fp + 1e-6))

    # ROC-AUC（One-vs-Rest 二值化）
    y_true_bin = label_binarize(y_true_idx, classes=range(len(labels)))
    probs = np.array(y_prob)
    auc_per_class = roc_auc_score(y_true_bin, probs, average=None)
    auc_macro = float(np.mean(auc_per_class))

    # 总体指标
    metrics = OrderedDict()
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['error_rate'] = 1.0 - metrics['accuracy']
    metrics['kappa'] = float(cohen_kappa_score(y_true_idx, y_pred_idx))
    metrics['auc_macro'] = auc_macro
    metrics['specificity_macro'] = float(np.mean(specificities))

    # 每类指标
    report = classification_report(
        y_true_idx, y_pred_idx, target_names=labels, digits=4, output_dict=True
    )
    per_class = OrderedDict()
    for i, name in enumerate(labels):
        per_class[name] = {
            'precision': report[name]['precision'],
            'recall': report[name]['recall'],
            'f1_score': report[name]['f1-score'],
            'specificity': float(specificities[i]),
            'auc': float(auc_per_class[i]),
            'support': int(report[name]['support']),
        }
    metrics['per_class'] = per_class

    # 汇总（含 macro）
    metrics['macro_precision'] = report['macro avg']['precision']
    metrics['macro_recall'] = report['macro avg']['recall']
    metrics['macro_f1'] = report['macro avg']['f1-score']

    return metrics, cm


def print_metrics_table(metrics):
    """打印指标表格（对齐论文常见格式）。"""
    print(f"\n{'类别':<12}{'Precision':>10}{'Recall':>10}{'F1':>10}"
          f"{'Specificity':>13}{'AUC':>10}{'Support':>9}")
    print("-" * 70)
    for name, m in metrics['per_class'].items():
        print(f"{name:<12}{m['precision']:>10.4f}{m['recall']:>10.4f}"
              f"{m['f1_score']:>10.4f}{m['specificity']:>13.4f}"
              f"{m['auc']:>10.4f}{m['support']:>9d}")
    print("-" * 70)
    print(f"{'Macro':<12}{metrics['macro_precision']:>10.4f}"
          f"{metrics['macro_recall']:>10.4f}{metrics['macro_f1']:>10.4f}"
          f"{metrics['specificity_macro']:>13.4f}{metrics['auc_macro']:>10.4f}")

    print(f"\n总体指标:")
    print(f"  Accuracy:   {metrics['accuracy']:.4f}")
    print(f"  Error Rate: {metrics['error_rate']:.4f}")
    print(f"  Kappa:      {metrics['kappa']:.4f}")


def evaluate_classification(model_path=None):
    """评估分类模型（完整测试集）"""
    if model_path is None:
        model_path = './classification/checkpoints/efficientnet_b0_tuned/best_model.pth'
    if not Path(model_path).exists():
        print(f"分类模型未找到: {model_path}")
        return

    predictor = BrainTumorPredictor(
        model_path=model_path,
        model_name='efficientnet_b0'
    )

    test_dir = Path('./classification_task/test')
    all_predictions = []
    all_labels = []
    all_probs = []

    print(f"\n开始批量分类评估 ({model_path})...")
    for class_name in CLASS_NAMES:
        class_dir = test_dir / class_name
        image_paths = list(class_dir.glob('*.jpg'))
        print(f"  处理 {class_name} ({len(image_paths)} 张)...")

        for img_path in image_paths:
            result = predictor.predict(img_path)
            all_predictions.append(result['predicted_class'])
            all_labels.append(class_name)
            all_probs.append([result['probabilities'][c] for c in CLASS_NAMES])

    # 扩展指标
    metrics, cm = compute_extended_metrics(all_labels, all_predictions, all_probs)

    print(f"\n{'='*70}")
    print(f"分类评估报告（测试集 {len(all_labels)} 张）")
    print(f"{'='*70}")
    print_metrics_table(metrics)

    # 混淆矩阵
    print(f"\n混淆矩阵:")
    print(f"{'':<12}", end='')
    for c in CLASS_NAMES:
        print(f"{c:>12}", end='')
    print()
    for i, true_c in enumerate(CLASS_NAMES):
        print(f"{true_c:<12}", end='')
        for j in range(len(CLASS_NAMES)):
            print(f"{cm[i, j]:>12d}", end='')
        print()

    # 保存报告
    save_dir = Path(model_path).parent
    report_path = save_dir / 'evaluation_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump({
            'model_path': model_path,
            'num_samples': len(all_labels),
            'confusion_matrix': cm.tolist(),
            'metrics': metrics,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n评估报告已保存到: {report_path}")


def evaluate_segmentation():
    """评估分割模型（优先 FP16 量化版，回退定稿 checkpoint）"""
    candidates = ['./deploy_models/seg_unet_fp16.pt',
                   './segmentation/checkpoints/unet_bce_dice_b4/best_model.pth']
    model_path = next((p for p in candidates if Path(p).exists()), None)
    if model_path is None:
        print(f"分割模型未找到: {candidates}")
        return

    predictor = SegmentationPredictor(
        model_path=model_path,
        model_name='unet'
    )

    test_dir = Path('./segmentation_task/test')
    image_dir = test_dir / 'images'
    mask_dir = test_dir / 'masks'

    print("\n开始批量分割评估...")
    dice_scores = []

    image_paths = sorted(image_dir.glob('*.jpg'))[:100]  # 取前100张评估
    for img_path in image_paths:
        mask_path = mask_dir / (img_path.stem + '.png')
        if not mask_path.exists():
            continue

        result = predictor.predict(img_path)
        pred_mask = result['binary_mask']

        # Load ground truth mask
        from PIL import Image
        gt_mask = np.array(Image.open(mask_path).convert('L').resize((224, 224)))
        gt_binary = (gt_mask > 127).astype(np.uint8)

        # Compute Dice
        intersection = (pred_mask * gt_binary).sum()
        union = pred_mask.sum() + gt_binary.sum()
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        dice_scores.append(dice)

    if dice_scores:
        print(f"\n{'='*60}")
        print(f"分割评估 ({len(dice_scores)} 张样本):")
        print(f"  平均 Dice: {np.mean(dice_scores):.4f}")
        print(f"  最高 Dice: {np.max(dice_scores):.4f}")
        print(f"  最低 Dice: {np.min(dice_scores):.4f}")


if __name__ == '__main__':
    import sys

    print("=" * 60)
    print("脑肿瘤模型批量评估")
    print("=" * 60)

    # 支持命令行指定模型路径: python batch_evaluate.py [分类模型路径]
    cls_path = sys.argv[1] if len(sys.argv) > 1 else None

    evaluate_classification(cls_path)
    print("\n" + "=" * 60 + "\n")
    evaluate_segmentation()
# batch_evaluate.py
# 批量评估分类 / 分割模型
from pathlib import Path
from predict import BrainTumorPredictor, SegmentationPredictor
from sklearn.metrics import accuracy_score, classification_report


def evaluate_classification():
    """评估分类模型"""
    model_path = './classification/checkpoints/efficientnet_b0/best_model.pth'
    if not Path(model_path).exists():
        print(f"分类模型未找到: {model_path}")
        return

    predictor = BrainTumorPredictor(
        model_path=model_path,
        model_name='efficientnet_b0'
    )

    test_dir = Path('./classification_task/test')
    all_predictions = []
    all_labels = []

    print("\n开始批量分类评估...")
    for class_name in ['glioma', 'meningioma', 'pituitary', 'no_tumor']:
        class_dir = test_dir / class_name
        image_paths = list(class_dir.glob('*.jpg'))
        print(f"  处理 {class_name} ({len(image_paths)} 张)...")

        for img_path in image_paths:
            result = predictor.predict(img_path)
            all_predictions.append(result['predicted_class'])
            all_labels.append(class_name)

    accuracy = accuracy_score(all_labels, all_predictions)
    print(f"\n{'='*60}")
    print(f"分类总体准确率: {accuracy:.4f}")
    print(f"\n详细分类报告:")
    print(classification_report(all_labels, all_predictions, digits=4))


def evaluate_segmentation():
    """评估分割模型（优先 FP16 量化版，回退定稿 checkpoint）"""
    candidates = ['./deploy_models/seg_unet_fp16.pt',
                   './segmentation/checkpoints/unet_bce_dice_b4/best_model.pth']
    model_path = next((p for p in candidates if Path(p).exists()), None)
    if model_path is None:
        print(f"分割模型未找到: {candidates}")
        return

    predictor = SegmentationPredictor(
        model_path=model_path,
        model_name='unet'
    )

    test_dir = Path('./segmentation_task/test')
    image_dir = test_dir / 'images'
    mask_dir = test_dir / 'masks'

    print("\n开始批量分割评估...")
    dice_scores = []

    image_paths = sorted(image_dir.glob('*.jpg'))[:100]  # 取前100张评估
    for img_path in image_paths:
        mask_path = mask_dir / (img_path.stem + '.png')
        if not mask_path.exists():
            continue

        result = predictor.predict(img_path)
        pred_mask = result['binary_mask']

        # Load ground truth mask
        from PIL import Image
        import numpy as np
        gt_mask = np.array(Image.open(mask_path).convert('L').resize((224, 224)))
        gt_binary = (gt_mask > 127).astype(np.uint8)

        # Compute Dice
        intersection = (pred_mask * gt_binary).sum()
        union = pred_mask.sum() + gt_binary.sum()
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        dice_scores.append(dice)

    if dice_scores:
        import numpy as np
        print(f"\n{'='*60}")
        print(f"分割评估 ({len(dice_scores)} 张样本):")
        print(f"  平均 Dice: {np.mean(dice_scores):.4f}")
        print(f"  最高 Dice: {np.max(dice_scores):.4f}")
        print(f"  最低 Dice: {np.min(dice_scores):.4f}")


if __name__ == '__main__':
    print("=" * 60)
    print("脑肿瘤模型批量评估")
    print("=" * 60)

    evaluate_classification()
    print("\n" + "=" * 60 + "\n")
    evaluate_segmentation()
