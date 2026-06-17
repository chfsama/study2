"""
BRISC 2025 Brain Tumor Classification Dataset
Data loading and preprocessing utilities
"""

import os
import json
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class BrainTumorDataset(Dataset):
    """
    Dataset class for BRISC 2025 brain tumor classification task.

    Directory structure:
    classification_task/
    ├── train/
    │   ├── glioma/
    │   ├── meningioma/
    │   ├── pituitary/
    │   └── no_tumor/
    └── test/
        ├── glioma/
        ├── meningioma/
        ├── pituitary/
        └── no_tumor/
    """

    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Root directory of the dataset
            split: 'train' or 'test'
            transform: Optional transform to be applied on images
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform

        # Class mapping
        self.class_names = ['glioma', 'meningioma', 'pituitary', 'no_tumor']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.class_names)}

        # Load image paths and labels
        self.samples = self._load_samples()

        print(f"Loaded {len(self.samples)} samples from {split} split")

    def _load_samples(self):
        """Load all image paths and their corresponding labels."""
        samples = []
        split_dir = self.root_dir / 'classification_task' / self.split

        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        for class_name in self.class_names:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                print(f"Warning: Class directory not found: {class_dir}")
                continue

            for img_path in class_dir.glob('*.jpg'):
                samples.append({
                    'path': str(img_path),
                    'label': self.class_to_idx[class_name],
                    'class_name': class_name
                })

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Returns:
            dict with keys: 'image', 'label', 'path', 'class_name'
        """
        sample = self.samples[idx]

        # Load image
        image = Image.open(sample['path']).convert('RGB')

        # Apply transforms
        if self.transform is not None:
            image = self.transform(image)

        return {
            'image': image,
            'label': torch.tensor(sample['label'], dtype=torch.long),
            'path': sample['path'],
            'class_name': sample['class_name']
        }

    def get_class_weights(self):
        """Calculate class weights for handling imbalanced dataset."""
        class_counts = np.zeros(len(self.class_names))
        for sample in self.samples:
            class_counts[sample['label']] += 1

        # Inverse frequency weighting
        total = sum(class_counts)
        class_weights = total / (len(class_counts) * class_counts + 1e-6)
        class_weights = class_weights / class_weights.sum()

        return torch.FloatTensor(class_weights)


def get_transforms(split='train', img_size=224):
    """
    Get data transforms for training or testing.

    Args:
        split: 'train' or 'test'
        img_size: Target image size

    Returns:
        torchvision.transforms.Compose object
    """
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet statistics
                std=[0.229, 0.224, 0.225]
            ),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])


def create_dataloaders(root_dir, batch_size=32, img_size=224, num_workers=4):
    """
    Create train and test dataloaders.

    Args:
        root_dir: Root directory of the dataset
        batch_size: Batch size for training
        img_size: Image size for resizing
        num_workers: Number of worker processes for data loading

    Returns:
        tuple: (train_loader, test_loader, class_names)
    """
    # Create datasets
    train_dataset = BrainTumorDataset(
        root_dir=root_dir,
        split='train',
        transform=get_transforms('train', img_size)
    )

    test_dataset = BrainTumorDataset(
        root_dir=root_dir,
        split='test',
        transform=get_transforms('test', img_size)
    )

    # Calculate class weights from training set
    class_weights = train_dataset.get_class_weights()

    # Create weighted sampler for balanced training
    train_labels = [sample['label'] for sample in train_dataset.samples]
    sample_weights = [class_weights[label].item() for label in train_labels]
    sampler = torch.utils.data.WeightedRandomSampler(
        sample_weights, len(sample_weights), replacement=True
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader, train_dataset.class_names


if __name__ == '__main__':
    # Test the dataset
    root_dir = '.'
    train_loader, test_loader, class_names = create_dataloaders(
        root_dir=root_dir,
        batch_size=8,
        num_workers=0
    )

    print(f"\nClass names: {class_names}")
    print(f"Training batches: {len(train_loader)}")
    print(f"Testing batches: {len(test_loader)}")

    # Check a sample batch
    for batch in train_loader:
        print(f"\nBatch shape: {batch['image'].shape}")
        print(f"Labels: {batch['label']}")
        print(f"Class names: {[class_names[l.item()] for l in batch['label']]}")
        break
