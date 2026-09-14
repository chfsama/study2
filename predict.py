"""
Brain Tumor Classification & Segmentation - Prediction Script
Load trained models and make predictions (cls / seg / multi-task)
"""

import torch
from PIL import Image
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from torchvision import transforms

from classification.model import create_model
from segmentation.model import create_segmentation_model


class BrainTumorPredictor:
    """
    Predictor class for brain tumor CLASSIFICATION only.
    Loads trained classification model and makes predictions.
    """

    def __init__(self, model_path, model_name='custom_cnn', num_classes=4):
        """
        Args:
            model_path: Path to the trained model checkpoint
            model_name: Model architecture name
            num_classes: Number of output classes
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = ['glioma', 'meningioma', 'pituitary', 'no_tumor']

        # Load model
        self.model = create_model(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=False
        ).to(self.device)

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"Model loaded from: {model_path}")
        print(f"Best test accuracy: {checkpoint.get('best_test_acc', 'N/A')}")

        # Transform for inference
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    @torch.no_grad()
    def predict(self, image_path):
        """
        Predict tumor type for a single image.

        Args:
            image_path: Path to the MRI image

        Returns:
            dict with prediction results
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')

        # Apply transform
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Forward pass
        outputs = self.model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

        # Get prediction
        predicted_class = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class].item()

        # Create result dictionary
        result = {
            'predicted_class': self.class_names[predicted_class],
            'confidence': confidence,
            'probabilities': {
                cls: prob.item()
                for cls, prob in zip(self.class_names, probabilities)
            },
            'image_path': str(image_path)
        }

        return result

    @torch.no_grad()
    def predict_batch(self, image_paths):
        """
        Predict tumor types for multiple images.

        Args:
            image_paths: List of image paths

        Returns:
            list of prediction results
        """
        results = []
        for img_path in image_paths:
            try:
                result = self.predict(img_path)
                results.append(result)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")

        return results

    def visualize_prediction(self, image_path, save_path=None):
        """
        Visualize prediction results.

        Args:
            image_path: Path to the MRI image
            save_path: Optional path to save the visualization
        """
        # Get prediction
        result = self.predict(image_path)

        # Load image
        image = Image.open(image_path)

        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Display image
        axes[0].imshow(image)
        axes[0].set_title(f"Prediction: {result['predicted_class']}", fontsize=14)
        axes[0].axis('off')

        # Display probabilities
        classes = list(result['probabilities'].keys())
        probs = list(result['probabilities'].values())
        colors = ['#2ecc71' if c == result['predicted_class'] else '#3498db' for c in classes]

        bars = axes[1].barh(classes, probs, color=colors, alpha=0.7)
        axes[1].set_xlabel('Probability', fontsize=12)
        axes[1].set_title('Class Probabilities', fontsize=14)
        axes[1].set_xlim(0, 1)

        # Add value labels
        for i, (bar, prob) in enumerate(zip(bars, probs)):
            axes[1].text(prob + 0.02, i, f'{prob:.3f}', va='center', fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        else:
            plt.show()


class SegmentationPredictor:
    """
    Predictor class for brain tumor SEGMENTATION.
    """

    def __init__(self, model_path, model_name='unet'):
        """
        Args:
            model_path: Path to the trained segmentation model checkpoint
            model_name: Segmentation model architecture name
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load checkpoint（兼容三模型集成 'state_dicts' / FP16 量化 'state_dict' / 训练版 'model_state_dict' / 裸权重）
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.is_ensemble = isinstance(checkpoint, dict) and 'state_dicts' in checkpoint
        if self.is_ensemble:
            # 三模型集成版：各模型 FP16，输出 sigmoid 概率平均（论文最终 Dice 0.8619）
            self.models = []
            for arch, sd in zip(checkpoint['archs'], checkpoint['state_dicts']):
                m = create_segmentation_model(arch, in_channels=3, out_channels=1).to(self.device)
                m.load_state_dict(sd)
                m.half().eval()
                self.models.append(m)
            self.model = None
            self.is_fp16 = True
            print(f"Segmentation ensemble loaded from: {model_path}")
            print(f"Archs: {checkpoint['archs']} | Best test Dice: "
                  f"{checkpoint.get('best_test_dice', 'N/A')}（概率平均）")
        else:
            # 轻量部署件（seg_lite32_fp16.pt）自带 features 键 → 按五层宽度构建
            # （arch 字段 'unet_lite32' 只是标识，UNet 结构相同）；无 features 键则用传入架构
            features = checkpoint.get('features') if isinstance(checkpoint, dict) else None
            arch = 'unet' if features else model_name
            self.model = create_segmentation_model(
                model_name=arch,
                in_channels=3,
                out_channels=1,
                features=features,
            ).to(self.device)
            self.is_fp16 = isinstance(checkpoint, dict) and 'state_dict' in checkpoint
            sd_key = 'state_dict' if self.is_fp16 else 'model_state_dict'
            state_dict = checkpoint.get(sd_key, checkpoint)
            self.model.load_state_dict(state_dict)
            if self.is_fp16:
                self.model.half()
            self.model.eval()
            print(f"Segmentation model loaded from: {model_path}")
            print(f"Best test Dice: "
                  f"{checkpoint.get('best_test_dice_fp16', checkpoint.get('best_test_dice', 'N/A'))}")
            if self.is_fp16:
                print("FP16 量化版（输入将自动转 half）")

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    @torch.no_grad()
    def predict(self, image_path, return_overlay=False):
        """
        Predict segmentation mask for a single image.

        Args:
            image_path: Path to the MRI image
            return_overlay: Whether to generate overlay visualization

        Returns:
            dict with segmentation results
        """
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        if self.is_fp16:
            input_tensor = input_tensor.half()

        # Forward pass（三模型集成：sigmoid 概率平均；单模型直接推理）
        if self.is_ensemble:
            x = input_tensor.half()
            p = None
            for m in self.models:
                out = m(x)
                if isinstance(out, list):
                    out = out[-1]
                pi = torch.sigmoid(out.float())
                p = pi if p is None else p + pi
            prob_map = (p / len(self.models))[0, 0].cpu().numpy()
        else:
            output = self.model(input_tensor)
            # Handle UNet++ deep supervision
            if isinstance(output, list):
                output = output[-1]
            prob_map = torch.sigmoid(output).float()[0, 0].cpu().numpy()
        binary_mask = (prob_map > 0.5).astype(np.uint8)

        result = {
            'image_path': str(image_path),
            'prob_map': prob_map,
            'binary_mask': binary_mask,
            'tumor_area_pixels': int(binary_mask.sum()),
            'tumor_area_ratio': float(binary_mask.sum() / binary_mask.size),
        }

        if return_overlay:
            result['overlay'] = self._create_overlay(
                np.array(image.resize((224, 224))), prob_map
            )

        return result

    def _create_overlay(self, image_np, prob_map):
        """Create heatmap overlay on the original image."""
        from matplotlib.cm import jet
        colored_mask = jet(prob_map)[:, :, :3]
        overlay = 0.6 * image_np / 255.0 + 0.4 * colored_mask
        overlay = (overlay / overlay.max() * 255).astype(np.uint8)
        return overlay

    def visualize_prediction(self, image_path, save_path=None):
        """Visualize segmentation prediction."""
        result = self.predict(image_path, return_overlay=True)
        image = Image.open(image_path)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Original
        axes[0].imshow(image)
        axes[0].set_title('Original MRI', fontsize=13)
        axes[0].axis('off')

        # Binary mask
        axes[1].imshow(result['binary_mask'], cmap='hot')
        axes[1].set_title(f'Segmentation Mask\n(Area: {result["tumor_area_pixels"]} px)', fontsize=13)
        axes[1].axis('off')

        # Overlay
        axes[2].imshow(result['overlay'])
        axes[2].set_title(f'Overlay\n(Tumor ratio: {result["tumor_area_ratio"]:.2%})', fontsize=13)
        axes[2].axis('off')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        plt.close()


class CombinedPredictor:
    """
    双模型联合预测器：同时运行分类模型和分割模型，输出综合结果。
    上传一张MRI图片 → 同时得到分类结果（什么肿瘤）和分割结果（肿瘤位置）。
    """

    def __init__(self, cls_model_path, seg_model_path,
                 cls_model_name='efficientnet_b0', seg_model_name='unet'):
        """
        Args:
            cls_model_path: 分类模型checkpoint路径
            seg_model_path: 分割模型checkpoint路径
            cls_model_name: 分类模型架构名
            seg_model_name: 分割模型架构名
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = ['glioma', 'meningioma', 'pituitary', 'no_tumor']

        # 加载分类模型
        self.cls_model = create_model(
            model_name=cls_model_name,
            num_classes=4,
            pretrained=False,
        ).to(self.device)
        ckpt = torch.load(cls_model_path, map_location=self.device, weights_only=False)
        self.cls_model.load_state_dict(ckpt['model_state_dict'])
        self.cls_model.eval()
        print(f"分类模型 [{cls_model_name}] 加载完成，最佳 Acc: {ckpt.get('best_test_acc', 'N/A')}")

        # 加载分割模型（轻量部署件自带 features 键 → unet + features 构建）
        ckpt = torch.load(seg_model_path, map_location=self.device, weights_only=False)
        features = ckpt.get('features') if isinstance(ckpt, dict) else None
        arch = 'unet' if features else seg_model_name
        self.seg_model = create_segmentation_model(
            model_name=arch,
            in_channels=3,
            out_channels=1,
            features=features,
        ).to(self.device)
        self.seg_is_fp16 = isinstance(ckpt, dict) and 'state_dict' in ckpt
        sd_key = 'state_dict' if self.seg_is_fp16 else 'model_state_dict'
        self.seg_model.load_state_dict(ckpt.get(sd_key, ckpt))
        if self.seg_is_fp16:
            self.seg_model.half()
        self.seg_model.eval()
        print(f"分割模型 [{seg_model_name}] 加载完成，"
              f"Dice: {ckpt.get('best_test_dice_fp16', ckpt.get('best_test_dice', 'N/A'))}")

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    @torch.no_grad()
    def predict(self, image_path):
        """
        对单张MRI图片同时进行分类和分割。

        Args:
            image_path: MRI图片路径

        Returns:
            dict with both classification and segmentation results
        """
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # 1. 分类
        cls_outputs = self.cls_model(input_tensor)
        probabilities = torch.softmax(cls_outputs, dim=1)[0]
        predicted_idx = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_idx].item()

        # 2. 分割（FP16 模型输入转 half，不影响分类模型的 fp32 输入）
        seg_input = input_tensor.half() if self.seg_is_fp16 else input_tensor
        seg_output = self.seg_model(seg_input)
        if isinstance(seg_output, list):
            seg_output = seg_output[-1]
        prob_map = torch.sigmoid(seg_output).float()[0, 0].cpu().numpy()
        binary_mask = (prob_map > 0.5).astype(np.uint8)

        return {
            # 分类结果
            'predicted_class': self.class_names[predicted_idx],
            'confidence': confidence,
            'probabilities': {
                cls: prob.item() for cls, prob in zip(self.class_names, probabilities)
            },
            # 分割结果
            'binary_mask': binary_mask,
            'prob_map': prob_map,
            'tumor_area_pixels': int(binary_mask.sum()),
            'tumor_area_ratio': float(binary_mask.sum() / binary_mask.size),
            'image_path': str(image_path),
        }

    def visualize_prediction(self, image_path, save_path=None):
        """可视化双模型联合预测结果。"""
        result = self.predict(image_path)
        image = Image.open(image_path)

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 原图 + 分类结果
        axes[0, 0].imshow(image)
        axes[0, 0].set_title(
            f"Classification: {result['predicted_class']}\n"
            f"Confidence: {result['confidence']:.2%}",
            fontsize=13,
        )
        axes[0, 0].axis('off')

        # 分割掩膜
        axes[0, 1].imshow(result['binary_mask'], cmap='hot')
        axes[0, 1].set_title(
            f"Segmentation Mask\nTumor area: {result['tumor_area_pixels']} px",
            fontsize=13,
        )
        axes[0, 1].axis('off')

        # 分割叠加
        from matplotlib.cm import jet
        image_np = np.array(image.resize((224, 224)))
        colored_mask = jet(result['prob_map'])[:, :, :3]
        overlay = 0.6 * image_np / 255.0 + 0.4 * colored_mask
        overlay = (overlay / overlay.max() * 255).astype(np.uint8)
        axes[1, 0].imshow(overlay)
        axes[1, 0].set_title('Segmentation Overlay', fontsize=13)
        axes[1, 0].axis('off')

        # 概率分布
        classes = list(result['probabilities'].keys())
        probs = list(result['probabilities'].values())
        colors_prob = ['#2ecc71' if c == result['predicted_class'] else '#3498db' for c in classes]
        axes[1, 1].barh(classes, probs, color=colors_prob, alpha=0.7)
        axes[1, 1].set_xlabel('Probability', fontsize=12)
        axes[1, 1].set_title('Class Probabilities', fontsize=13)
        axes[1, 1].set_xlim(0, 1)
        for i, prob in enumerate(probs):
            axes[1, 1].text(prob + 0.02, i, f'{prob:.3f}', va='center')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        plt.close()


def main():
    """Example usage."""
    print("=" * 60)
    print("Brain Tumor Prediction Demo")
    print("=" * 60)
    print()
    print("Available predictors:")
    print("  1. BrainTumorPredictor   - Classification only")
    print("  2. SegmentationPredictor  - Segmentation only")
    print("  3. CombinedPredictor      - Classifier + Segmenter (two models)")
    print()
    print("Usage examples:")
    print("  from predict import BrainTumorPredictor")
    print("  predictor = BrainTumorPredictor('./checkpoints/best_model.pth', 'efficientnet_b0')")
    print("  result = predictor.predict('path/to/image.jpg')")
    print()
    print("  from predict import SegmentationPredictor")
    print("  predictor = SegmentationPredictor(")
    print("      './deploy_models/seg_lite32_fp16.pt', 'unet')  # 轻量部署版（8.6MB）")
    print("  result = predictor.predict('path/to/image.jpg')")
    print("  # 论文对照：三模型集成件 seg_ensemble_fp16.pt（Dice 0.8619）同样可直接加载")
    print()
    print("  from predict import CombinedPredictor")
    print("  predictor = CombinedPredictor(")
    print("      cls_model_path='./classification/checkpoints/efficientnet_b0/best_model.pth',")
    print("      seg_model_path='./deploy_models/seg_lite32_fp16.pt',")
    print("      cls_model_name='efficientnet_b0', seg_model_name='unet',")
    print("  )")
    print("  result = predictor.predict('path/to/image.jpg')")
    print("  # result['predicted_class'] -> 分类结果")
    print("  # result['binary_mask']     -> 分割掩膜")


if __name__ == '__main__':
    main()
