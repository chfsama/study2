"""
Brain Tumor Classification - Prediction Script
Load trained model and make predictions on new images
"""

import torch
from PIL import Image
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from torchvision import transforms

from model import create_model
from dataset import get_transforms


class BrainTumorPredictor:
    """
    Predictor class for brain tumor classification.
    Loads trained model and makes predictions on new images.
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
        checkpoint = torch.load(model_path, map_location=self.device)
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
        original_size = image.size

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


def main():
    """Example usage of the predictor."""
    # Configuration
    model_path = './checkpoints/best_model.pth'
    model_name = 'efficientnet_b0'  # Use EfficientNet-B0 model
    image_dir = './classification_task/test/glioma'

    # Check if model exists
    if not Path(model_path).exists():
        print(f"Model not found at: {model_path}")
        print("Please train the model first using: python train.py")
        return

    # Create predictor
    predictor = BrainTumorPredictor(
        model_path=model_path,
        model_name=model_name  # Pass model_name parameter
    )

    # Test on a few images
    image_paths = list(Path(image_dir).glob('*.jpg'))[:5]

    print("\nMaking predictions...")
    print("=" * 60)

    for img_path in image_paths:
        result = predictor.predict(img_path)
        print(f"\nImage: {img_path.name}")
        print(f"  Predicted: {result['predicted_class']}")
        print(f"  Confidence: {result['confidence']:.4f}")
        print(f"  Probabilities:")
        for cls, prob in result['probabilities'].items():
            marker = " <--" if cls == result['predicted_class'] else ""
            print(f"    {cls}: {prob:.4f}{marker}")

    # Visualize one prediction
    if image_paths:
        predictor.visualize_prediction(
            image_paths[0],
            save_path='./prediction_visualization.png'
        )


if __name__ == '__main__':
    main()
