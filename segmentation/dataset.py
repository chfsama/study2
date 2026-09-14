"""
BRISC 2025 Brain Tumor Segmentation Dataset
Data loading and preprocessing for segmentation task
"""

import re
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# Class code mapping from filename
CLASS_CODE_MAP = {
    'gl': 'glioma',
    'me': 'meningioma',
    'pi': 'pituitary',
}
CLASS_NAMES = ['glioma', 'meningioma', 'pituitary']
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASS_NAMES)}


def parse_segmentation_filename(filename):
    """
    Parse BRISC segmentation filename.
    Format: brisc2025_{split}_{id}_{class_code}_{view}_t1.{ext}
    
    Returns:
        dict with sample_id, class_code, class_name, view
    """
    pattern = r'brisc2025_(\w+)_(\d+)_(\w+)_(\w+)_t1\.\w+'
    match = re.match(pattern, filename)
    if match:
        return {
            'split': match.group(1),
            'sample_id': match.group(2),
            'class_code': match.group(3),
            'view': match.group(4),
        }
    return None


class BrainTumorSegmentationDataset(Dataset):
    """
    Dataset class for BRISC 2025 brain tumor segmentation task.
    
    Directory structure:
    segmentation_task/
    ├── train/
    │   ├── images/  (brisc2025_train_xxxxx_XX_XX_t1.jpg)
    │   └── masks/   (brisc2025_train_xxxxx_XX_XX_t1.png)
    └── test/
        ├── images/  (brisc2025_test_xxxxx_XX_XX_t1.jpg)
        └── masks/   (brisc2025_test_xxxxx_XX_XX_t1.png)
    """

    def __init__(self, root_dir, split='train', transform=None, mask_transform=None,
                 img_size=224, mask_size=None):
        """
        Args:
            root_dir: Root directory of the dataset
            split: 'train' or 'test'
            transform: Image transforms (augmentation for training)
            mask_transform: Mask transforms (applied to mask only)
            img_size: Image resize size
            mask_size: Mask resize size (defaults to img_size)
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.img_size = img_size
        self.mask_size = mask_size or img_size

        # Image and mask directories
        self.image_dir = self.root_dir / 'segmentation_task' / split / 'images'
        self.mask_dir = self.root_dir / 'segmentation_task' / split / 'masks'

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        # Set up transforms
        self.transform = transform or self._default_transform(split)
        self.mask_transform = mask_transform or self._default_mask_transform(split)

        # Load samples
        self.samples = self._load_samples()
        print(f"Loaded {len(self.samples)} segmentation samples from {split} split")

    def _default_transform(self, split):
        """Default image transforms."""
        if split == 'train':
            return transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                # affine 吸收旋转 + 新增平移/缩放（mask 侧同步 seed 参数一致）
                transforms.RandomAffine(degrees=10, translate=(0.06, 0.06),
                                        scale=(0.92, 1.08)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])
        else:
            return transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])

    def _default_mask_transform(self, split):
        """Default mask transforms (no normalization for masks)."""
        if split == 'train':
            return transforms.Compose([
                transforms.Resize((self.mask_size, self.mask_size),
                                  interpolation=transforms.InterpolationMode.NEAREST),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(
                    degrees=10, translate=(0.06, 0.06), scale=(0.92, 1.08),
                    interpolation=transforms.InterpolationMode.NEAREST),
                transforms.ToTensor(),
            ])
        else:
            return transforms.Compose([
                transforms.Resize((self.mask_size, self.mask_size),
                                  interpolation=transforms.InterpolationMode.NEAREST),
                transforms.ToTensor(),
            ])

    def _load_samples(self):
        """Load all image-mask pairs."""
        samples = []
        for img_path in sorted(self.image_dir.glob('*.jpg')):
            # Corresponding mask path (same name, .png extension)
            mask_path = self.mask_dir / (img_path.stem + '.png')
            if mask_path.exists():
                parsed = parse_segmentation_filename(img_path.name)
                class_name = CLASS_CODE_MAP.get(parsed['class_code'], 'unknown') if parsed else 'unknown'
                samples.append({
                    'image_path': str(img_path),
                    'mask_path': str(mask_path),
                    'class_name': class_name,
                    'class_idx': CLASS_TO_IDX.get(class_name, -1),
                    'view': parsed['view'] if parsed else 'unknown',
                })
            else:
                print(f"Warning: Mask not found for {img_path.name}")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Returns:
            dict with keys: 'image', 'mask', 'class_name', 'class_idx', 'image_path', 'mask_path'
        """
        sample = self.samples[idx]

        # Load image
        image = Image.open(sample['image_path']).convert('RGB')

        # Load mask (grayscale)
        mask = Image.open(sample['mask_path']).convert('L')

        # Apply transforms
        # Use same random seed for synchronized augmentation
        seed = torch.randint(0, 2**32, (1,)).item()

        torch.manual_seed(seed)
        image = self.transform(image)

        torch.manual_seed(seed)
        mask = self.mask_transform(mask)

        # Binarize mask: values > 127 → 1 (tumor), else 0 (background)
        mask_binary = (mask > 0.5).float()

        return {
            'image': image,
            'mask': mask_binary,
            'mask_raw': mask,  # Keep raw for visualization
            'class_name': sample['class_name'],
            'class_idx': torch.tensor(sample['class_idx'], dtype=torch.long),
            'image_path': sample['image_path'],
            'mask_path': sample['mask_path'],
        }


def create_segmentation_dataloaders(root_dir, batch_size=8, img_size=224,
                                    num_workers=0):
    """
    Create train and test dataloaders for segmentation.
    
    Returns:
        tuple: (train_loader, test_loader)
    """
    train_dataset = BrainTumorSegmentationDataset(
        root_dir=root_dir,
        split='train',
        img_size=img_size,
    )

    test_dataset = BrainTumorSegmentationDataset(
        root_dir=root_dir,
        split='test',
        img_size=img_size,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


if __name__ == '__main__':
    # Test the dataset
    root_dir = '.'
    train_loader, test_loader = create_segmentation_dataloaders(
        root_dir=root_dir,
        batch_size=4,
        num_workers=0,
    )

    print(f"\nTraining batches: {len(train_loader)}")
    print(f"Testing batches: {len(test_loader)}")

    for batch in train_loader:
        print(f"\nBatch image shape: {batch['image'].shape}")
        print(f"Batch mask shape: {batch['mask'].shape}")
        print(f"Batch class names: {batch['class_name']}")
        print(f"Mask value range: [{batch['mask'].min():.3f}, {batch['mask'].max():.3f}]")
        break
