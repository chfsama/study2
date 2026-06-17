# Brain Tumor Classification Model - BRISC 2025

This project implements a deep learning-based brain tumor classification system using the BRISC 2025 MRI dataset.

## Project Structure

```
brisc2025/
├── dataset.py          # Data loading and preprocessing
├── model.py            # CNN model architectures
├── train.py            # Training and evaluation pipeline
├── predict.py          # Prediction script for inference
├── requirements.txt    # Python dependencies
└── MODEL_README.md     # This file
```

## Features

- **Multiple Model Architectures**:
  - Custom CNN: Designed specifically for MRI image classification
  - ResNet18: Transfer learning with pre-trained weights
  - EfficientNet-B0: Lightweight and efficient architecture

- **Data Augmentation**:
  - Random horizontal flipping
  - Random rotation
  - Color jittering
  - Normalization with ImageNet statistics

- **Training Features**:
  - Class weight balancing for imbalanced dataset
  - Weighted random sampling
  - Learning rate scheduling (ReduceLROnPlateau)
  - Checkpoint saving and best model tracking
  - Comprehensive evaluation metrics

- **Visualization**:
  - Training history plots (loss and accuracy curves)
  - Confusion matrix visualization
  - Classification report
  - Prediction visualization with probability bars

## Installation

1. Install required dependencies:

```bash
pip install -r requirements.txt
```

2. Verify PyTorch installation:

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())  # Check GPU availability
```

## Usage

### Training

Run the training script with default configuration:

```bash
python train.py
```

To customize training parameters, edit the `get_default_config()` function in `train.py`:

```python
config = {
    'root_dir': '.',              # Dataset root directory
    'save_dir': './checkpoints',  # Directory to save models
    'model_name': 'custom_cnn',   # Options: 'custom_cnn', 'resnet18', 'efficientnet_b0'
    'batch_size': 32,
    'img_size': 224,
    'num_epochs': 50,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'optimizer': 'adam',          # Options: 'adam', 'sgd'
    'num_workers': 4,
    'pretrained': True,
}
```

### Inference

After training, use the trained model to make predictions:

```bash
python predict.py
```

Or use the predictor programmatically:

```python
from predict import BrainTumorPredictor

# Load trained model
predictor = BrainTumorPredictor(model_path='./checkpoints/best_model.pth')

# Make prediction
result = predictor.predict('path/to/mri_image.jpg')
print(f"Prediction: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.4f}")

# Visualize prediction
predictor.visualize_prediction('path/to/mri_image.jpg', save_path='output.png')
```

## Model Performance

The models are evaluated using:
- Accuracy
- Precision, Recall, F1-score (per class)
- Confusion Matrix
- Training/Validation Loss and Accuracy curves

Results are saved in the `checkpoints/` directory:
- `best_model.pth`: Best performing model checkpoint
- `classification_report.txt`: Detailed classification metrics
- `confusion_matrix.png`: Confusion matrix visualization
- `training_history.png`: Training curves
- `training_history.json`: Raw training history data

## Classes

The model classifies MRI images into 4 categories:
1. **Glioma**: Most common type of primary brain tumor
2. **Meningioma**: Tumor arising from the meninges
3. **Pituitary**: Tumor in the pituitary gland
4. **No Tumor**: Healthy brain tissue

## Tips for Better Performance

1. **Use GPU**: Training is significantly faster with CUDA-enabled GPU
2. **Transfer Learning**: Use `resnet18` or `efficientnet_b0` with pretrained weights for better results
3. **Increase Epochs**: Train for more epochs if the model hasn't converged
4. **Hyperparameter Tuning**: Experiment with learning rate, batch size, and optimizer settings
5. **Data Augmentation**: Adjust augmentation parameters based on your specific needs

## Troubleshooting

**Issue**: Out of memory error
- **Solution**: Reduce `batch_size` in the config

**Issue**: Slow training
- **Solution**: Use GPU, reduce `num_workers`, or use a smaller model like `efficientnet_b0`

**Issue**: Poor accuracy
- **Solution**: Try transfer learning models, increase training epochs, or adjust learning rate

## Citation

If you use this code with the BRISC 2025 dataset, please cite:

```bibtex
@article{fateh2025brisc,
  title={Brisc: Annotated dataset for brain tumor segmentation and classification with swin-hafnet},
  author={Fateh, Amirreza and Rezvani, Yasin and Moayedi, Sara and Rezvani, Sadjad and Fateh, Fatemeh and Fateh, Mansoor and Abolghasemi, Vahid},
  journal={arXiv preprint arXiv:2506.14318},
  year={2025}
}
```
