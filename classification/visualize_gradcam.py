"""
Grad-CAM Visualization for Brain Tumor Classification Models

Generates Class Activation Maps to explain model predictions.
Supports all models from model.py including CNN, ResNet, EfficientNet,
ViT, Swin Transformer, and ConvNeXt.

Usage:
    python visualize_gradcam.py --image path/to/image.jpg --model efficientnet_b0
    python visualize_gradcam.py --image path/to/image.jpg --model vit --target-layer last
"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

from model import create_model


class GradCAM:
    """
    Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.
    https://arxiv.org/abs/1610.02391

    Computes a coarse localization map highlighting important regions
    for a given prediction by using the gradients flowing into the last
    convolutional layer.
    """

    def __init__(self, model, target_layer):
        """
        Args:
            model: PyTorch model
            target_layer: Target layer module to visualize (e.g. model.features[-1])
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        """Register forward/backward hooks on target layer."""

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: (1, 3, H, W) normalized tensor
            target_class: Target class index. If None, uses predicted class.

        Returns:
            heatmap: (H, W) numpy array of class activation values
        """
        self.model.zero_grad()

        # Forward pass
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass for target class
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1.0
        output.backward(gradient=one_hot)

        # Get gradients and activations
        gradients = self.gradients  # (1, C, H, W)
        activations = self.activations  # (1, C, H, W)

        # Global average pooling of gradients
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination
        cam = (weights * activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)  # Apply ReLU to keep positive influences only

        # Resize to input size
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode='bilinear',
            align_corners=False,
        )

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam


def find_target_layer(model, model_name):
    """
    Automatically find the last convolutional/feature layer for Grad-CAM.

    Args:
        model: PyTorch model
        model_name: Model name string

    Returns:
        Target layer module
    """
    if model_name == 'custom_cnn':
        return model.features[-1]
    elif model_name == 'resnet18':
        return model.model.layer4[-1]
    elif model_name.startswith('efficientnet'):
        # Last MBConv block
        return model.model.features[-1][0]
    elif model_name == 'vit':
        # For ViT, use the encoder blocks (last block)
        return model.model.encoder.layers[-1]
    elif model_name == 'swin':
        # For Swin, use the last feature stage
        return model.model.features[-1][-1]
    elif model_name == 'convnext':
        # For ConvNeXt, use the last stage
        return model.model.features[-1][-1]
    else:
        raise ValueError(f"Unknown model: {model_name}")


def visualize_gradcam(image_path, model_name='efficientnet_b0',
                       target_class=None, output_path=None,
                       alpha=0.5, device='cpu'):
    """
    Generate and visualize Grad-CAM for a single image.

    Args:
        image_path: Path to input image
        model_name: Model architecture name
        target_class: Target class (None = predicted)
        output_path: Save path (None = display only)
        alpha: Overlay transparency
        device: Device to run on
    """
    # Load model
    model = create_model(model_name, num_classes=4, pretrained=False)
    model = model.to(device)
    model.eval()

    # Load and preprocess image
    from dataset import get_transforms
    transform = get_transforms('test', img_size=224)

    pil_image = Image.open(image_path).convert('RGB')
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    # Find target layer
    target_layer = find_target_layer(model, model_name)

    # Generate Grad-CAM
    gradcam = GradCAM(model, target_layer)
    heatmap = gradcam.generate(input_tensor, target_class)

    # Get prediction
    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()
        pred_prob = probs[0, pred_class].item()

    # Class names
    class_names = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

    # Visualize
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    img_np = np.array(pil_image.resize((224, 224)))
    axes[0].imshow(img_np)
    axes[0].set_title(f'Original Image\n{Path(image_path).name}')
    axes[0].axis('off')

    # Heatmap
    axes[1].imshow(heatmap, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title(f'Grad-CAM Heatmap\nPred: {class_names[pred_class]} ({pred_prob:.2%})')
    axes[1].axis('off')

    # Overlay
    axes[2].imshow(img_np)
    axes[2].imshow(heatmap, cmap='jet', alpha=alpha, vmin=0, vmax=1)
    axes[2].set_title(f'Overlay (alpha={alpha})')
    axes[2].axis('off')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Grad-CAM saved to: {output_path}")
    else:
        plt.show()
    plt.close()


def batch_gradcam(image_dir, model_name='efficientnet_b0',
                   output_dir='./gradcam_results', device='cpu'):
    """Generate Grad-CAM for all images in a directory."""
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_paths.extend(list(image_dir.glob(ext)))

    print(f"Found {len(image_paths)} images in {image_dir}")

    for img_path in image_paths:
        out_path = output_dir / f"{img_path.stem}_gradcam_{model_name}.png"
        print(f"Processing: {img_path.name}")
        try:
            visualize_gradcam(
                str(img_path), model_name=model_name,
                output_path=str(out_path), device=device,
            )
        except Exception as e:
            print(f"  Error: {e}")

    print(f"\nAll Grad-CAM results saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Grad-CAM Visualization for Brain Tumor Classification'
    )
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image or directory')
    parser.add_argument('--model', type=str, default='efficientnet_b0',
                        choices=['custom_cnn', 'resnet18', 'efficientnet_b0',
                                 'vit', 'swin', 'convnext'],
                        help='Model architecture')
    parser.add_argument('--class-idx', type=int, default=None,
                        help='Target class index (default: predicted)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for single image')
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='Overlay transparency')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda/cpu)')
    parser.add_argument('--batch', action='store_true',
                        help='Process all images in directory')

    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    image_path = Path(args.image)

    if args.batch or image_path.is_dir():
        batch_gradcam(
            image_dir=image_path,
            model_name=args.model,
            output_dir=args.output or './gradcam_results',
            device=device,
        )
    else:
        visualize_gradcam(
            image_path=str(image_path),
            model_name=args.model,
            target_class=args.class_idx,
            output_path=args.output,
            alpha=args.alpha,
            device=device,
        )


if __name__ == '__main__':
    main()
