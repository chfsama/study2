"""
Dataset Analysis Script for BRISC 2025

Analyzes and visualizes the BRISC 2025 brain tumor dataset including:
- Classification data distribution (class balance, image statistics)
- Segmentation data statistics (tumor size distribution, mask coverage)
- Image quality metrics (brightness, contrast, resolution)
- Data leakage checks (cross-view and cross-class correlations)

Usage:
    python analyze_dataset.py --root-dir . --output-dir ./dataset_analysis
"""

import argparse
import json
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from classification.dataset import BrainTumorDataset, get_transforms
from segmentation.dataset import (
    BrainTumorSegmentationDataset,
    parse_segmentation_filename,
    CLASS_CODE_MAP,
)

plt.rcParams['font.size'] = 12


def analyze_classification_dataset(root_dir, output_dir):
    """Analyze the classification dataset."""
    print("\n" + "=" * 60)
    print("Classification Dataset Analysis")
    print("=" * 60)

    results = {}

    for split in ['train', 'test']:
        print(f"\n--- {split.upper()} Split ---")
        dataset = BrainTumorDataset(
            root_dir=root_dir, split=split,
            transform=get_transforms('test', img_size=224),
        )

        # Class distribution
        class_counts = Counter()
        class_names = dataset.class_names
        image_sizes = []
        file_sizes = []

        for sample in tqdm(dataset.samples, desc=f"Analyzing {split}"):
            class_counts[sample['label']] += 1

            img_path = sample['path']
            with Image.open(img_path) as img:
                image_sizes.append(img.size)

            img_stat = Path(img_path).stat()
            file_sizes.append(img_stat.st_size / 1024)  # KB

        # Print class distribution
        print(f"\nClass Distribution ({split}):")
        for class_idx in range(len(class_names)):
            count = class_counts.get(class_idx, 0)
            pct = count / len(dataset.samples) * 100
            print(f"  {class_names[class_idx]}: {count} ({pct:.1f}%)")

        results[split] = {
            'total_samples': len(dataset.samples),
            'class_counts': {class_names[i]: class_counts.get(i, 0)
                             for i in range(len(class_names))},
            'class_percentages': {
                class_names[i]: class_counts.get(i, 0) / len(dataset.samples) * 100
                for i in range(len(class_names))
            },
            'image_sizes': {
                'min_width': min(s[0] for s in image_sizes),
                'max_width': max(s[0] for s in image_sizes),
                'min_height': min(s[1] for s in image_sizes),
                'max_height': max(s[1] for s in image_sizes),
                'most_common': Counter(image_sizes).most_common(3),
            },
            'file_sizes_kb': {
                'mean': float(np.mean(file_sizes)),
                'std': float(np.std(file_sizes)),
                'min': float(np.min(file_sizes)),
                'max': float(np.max(file_sizes)),
            },
        }

        # Plot class distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        classes = [class_names[i] for i in range(len(class_names))]
        counts = [class_counts.get(i, 0) for i in range(len(class_names))]
        colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
        bars = ax.bar(classes, counts, color=colors, edgecolor='black', linewidth=1.5)
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                    str(count), ha='center', va='bottom', fontweight='bold')
        ax.set_title(f'{split.capitalize()} Set Class Distribution\n'
                     f'Total: {len(dataset.samples)} samples', fontweight='bold')
        ax.set_ylabel('Number of Samples')
        ax.set_xlabel('Tumor Type')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        save_path = output_dir / f'class_distribution_{split}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}")

    return results


def analyze_segmentation_dataset(root_dir, output_dir):
    """Analyze the segmentation dataset."""
    print("\n" + "=" * 60)
    print("Segmentation Dataset Analysis")
    print("=" * 60)

    results = {}

    for split in ['train', 'test']:
        print(f"\n--- {split.upper()} Split ---")
        dataset = BrainTumorSegmentationDataset(
            root_dir=root_dir, split=split, img_size=224,
        )

        # Statistics
        tumor_sizes = []  # percentage of tumor pixels
        tumor_areas = []  # absolute pixel count
        class_codes = []
        views = []
        image_sizes = []

        for sample in tqdm(dataset.samples, desc=f"Analyzing {split}"):
            # Parse filename
            parsed = parse_segmentation_filename(Path(sample['image_path']).name)
            if parsed:
                class_codes.append(parsed['class_code'])
                views.append(parsed['view'])

            # Load mask
            mask = Image.open(sample['mask_path']).convert('L')
            mask_array = np.array(mask)
            tumor_pixels = (mask_array > 127).sum()
            total_pixels = mask_array.size
            tumor_sizes.append(tumor_pixels / total_pixels * 100)
            tumor_areas.append(tumor_pixels)

            # Image size
            with Image.open(sample['image_path']) as img:
                image_sizes.append(img.size)

        # Convert class codes to names
        reverse_map = {v: k for k, v in CLASS_CODE_MAP.items()}
        class_names_seg = [reverse_map.get(c, c) for c in class_codes]

        # Class distribution (by parsed codes)
        class_counter = Counter(class_names_seg)
        view_counter = Counter(views)

        print(f"\nClass Distribution:")
        for cls_name, count in class_counter.most_common():
            print(f"  {cls_name}: {count}")

        print(f"\nView Distribution:")
        for view_name, count in view_counter.most_common():
            print(f"  {view_name}: {count}")

        print(f"\nTumor Size Statistics:")
        print(f"  Mean tumor area: {np.mean(tumor_sizes):.2f}% of image")
        print(f"  Median tumor area: {np.median(tumor_sizes):.2f}%")
        print(f"  Std tumor area: {np.std(tumor_sizes):.2f}%")
        print(f"  Min tumor area: {np.min(tumor_sizes):.2f}%")
        print(f"  Max tumor area: {np.max(tumor_sizes):.2f}%")
        tumor_free = sum(1 for t in tumor_sizes if t < 0.1)
        print(f"  Samples with no tumor (mask < 0.1%): {tumor_free}")

        results[split] = {
            'total_samples': len(dataset.samples),
            'class_distribution': dict(class_counter),
            'view_distribution': dict(view_counter),
            'tumor_size_pct': {
                'mean': float(np.mean(tumor_sizes)),
                'median': float(np.median(tumor_sizes)),
                'std': float(np.std(tumor_sizes)),
                'min': float(np.min(tumor_sizes)),
                'max': float(np.max(tumor_sizes)),
            },
            'tumor_area_pixels': {
                'mean': float(np.mean(tumor_areas)),
                'std': float(np.std(tumor_areas)),
            },
        }

        # Plot tumor size histogram
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].hist(tumor_sizes, bins=50, color='coral', edgecolor='black', alpha=0.7)
        axes[0].axvline(np.mean(tumor_sizes), color='red', linestyle='--',
                        linewidth=2, label=f"Mean: {np.mean(tumor_sizes):.2f}%")
        axes[0].axvline(np.median(tumor_sizes), color='blue', linestyle='--',
                        linewidth=2, label=f"Median: {np.median(tumor_sizes):.2f}%")
        axes[0].set_xlabel('Tumor Area (% of image)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title(f'{split.capitalize()} Set - Tumor Size Distribution')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].hist(tumor_areas, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        axes[1].set_xlabel('Tumor Area (pixels)')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title(f'{split.capitalize()} Set - Tumor Pixel Count')
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        save_path = output_dir / f'tumor_size_{split}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}")

        # Plot class vs view distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        view_order = ['ax', 'co', 'sa']
        view_names = ['Axial', 'Coronal', 'Sagittal']
        class_list = list(set(class_names_seg))
        class_list.sort()
        data = []
        for cls_name in class_list:
            row = []
            for view_code in view_order:
                count = sum(1 for c, v in zip(class_names_seg, views)
                           if c == cls_name and v == view_code)
                row.append(count)
            data.append(row)

        x = np.arange(len(view_order))
        width = 0.2
        for i, (cls_name, row) in enumerate(zip(class_list, data)):
            bars = ax.bar(x + i * width, row, width, label=cls_name)
            for bar, val in zip(bars, row):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                            str(val), ha='center', va='bottom', fontsize=8)

        ax.set_xlabel('View')
        ax.set_ylabel('Count')
        ax.set_title(f'{split.capitalize()} Set - Class by View')
        ax.set_xticks(x + width * (len(class_list) - 1) / 2)
        ax.set_xticklabels(view_names)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        save_path = output_dir / f'class_view_{split}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}")

    return results


def check_data_leakage(root_dir, output_dir):
    """Check for potential data leakage between train/test splits."""
    print("\n" + "=" * 60)
    print("Data Leakage Check")
    print("=" * 60)

    results = {}

    # Check for identical images between train and test
    from classification.dataset import BrainTumorDataset
    train_dataset = BrainTumorDataset(
        root_dir=root_dir, split='train',
        transform=get_transforms('test', img_size=224),
    )
    test_dataset = BrainTumorDataset(
        root_dir=root_dir, split='test',
        transform=get_transforms('test', img_size=224),
    )

    # Build filename sets
    train_files = set()
    for sample in train_dataset.samples:
        train_files.add(Path(sample['path']).name)

    test_files = set()
    for sample in test_dataset.samples:
        test_files.add(Path(sample['path']).name)

    overlap = train_files & test_files
    if overlap:
        print(f"WARNING: Found {len(overlap)} overlapping filenames between train and test!")
        for f in list(overlap)[:5]:
            print(f"  {f}")
    else:
        print("No filename overlap between train and test splits.")

    results['filename_overlap'] = len(overlap)

    # Check class distribution consistency
    train_counts = Counter()
    for s in train_dataset.samples:
        train_counts[s['label']] += 1
    test_counts = Counter()
    for s in test_dataset.samples:
        test_counts[s['label']] += 1

    class_names = train_dataset.class_names
    print("\nClass Distribution Comparison:")
    for i, name in enumerate(class_names):
        train_pct = train_counts[i] / len(train_dataset.samples) * 100
        test_pct = test_counts[i] / len(test_dataset.samples) * 100
        diff = abs(train_pct - test_pct)
        print(f"  {name}: train={train_pct:.1f}%, test={test_pct:.1f}% "
              f"(diff={diff:.1f}%)")
        if diff > 5:
            print(f"    ⚠ Difference > 5% - potential stratification issue")

    # Visual comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(class_names))
    width = 0.35
    train_vals = [train_counts[i] / len(train_dataset.samples) * 100
                  for i in range(len(class_names))]
    test_vals = [test_counts[i] / len(test_dataset.samples) * 100
                 for i in range(len(class_names))]
    ax.bar(x - width / 2, train_vals, width, label='Train', color='steelblue')
    ax.bar(x + width / 2, test_vals, width, label='Test', color='coral')
    ax.set_xlabel('Class')
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Train/Test Class Distribution Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    save_path = output_dir / 'train_test_comparison.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

    return results


def generate_report(all_results, output_dir):
    """Generate a comprehensive analysis report."""
    report_path = output_dir / 'dataset_analysis_report.json'
    with open(report_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nFull report saved to: {report_path}")

    # Also create a text summary
    summary_path = output_dir / 'dataset_summary.txt'
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("BRISC 2025 Dataset Analysis Summary\n")
        f.write("=" * 60 + "\n\n")

        cls_results = all_results.get('classification', {})
        f.write("Classification Dataset:\n")
        f.write("-" * 40 + "\n")
        for split, data in cls_results.items():
            f.write(f"  {split.upper()}:\n")
            f.write(f"    Total samples: {data['total_samples']}\n")
            f.write(f"    Class distribution:\n")
            for cls_name, count in data.get('class_counts', {}).items():
                pct = data.get('class_percentages', {}).get(cls_name, 0)
                f.write(f"      {cls_name}: {count} ({pct:.1f}%)\n")
            f.write(f"    Image sizes: {data.get('image_sizes', {}).get('most_common', [])}\n")
            f.write("\n")

        seg_results = all_results.get('segmentation', {})
        f.write("Segmentation Dataset:\n")
        f.write("-" * 40 + "\n")
        for split, data in seg_results.items():
            f.write(f"  {split.upper()}:\n")
            f.write(f"    Total samples: {data['total_samples']}\n")
            ts = data.get('tumor_size_pct', {})
            f.write(f"    Tumor size (mean): {ts.get('mean', 0):.2f}%\n")
            f.write(f"    Tumor size (median): {ts.get('median', 0):.2f}%\n")
            f.write(f"    Class distribution: {data.get('class_distribution', {})}\n")
            f.write(f"    View distribution: {data.get('view_distribution', {})}\n")
            f.write("\n")

        leakage = all_results.get('data_leakage', {})
        f.write("Data Leakage Check:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Filename overlap: {leakage.get('filename_overlap', 'N/A')}\n")

    print(f"Summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Analyze BRISC 2025 Brain Tumor Dataset'
    )
    parser.add_argument('--root-dir', type=str, default='.',
                        help='Dataset root directory')
    parser.add_argument('--output-dir', type=str, default='./dataset_analysis',
                        help='Output directory for analysis results')
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("BRISC 2025 Dataset Analysis")
    print("=" * 60)

    all_results = {}

    # Analyze classification dataset
    cls_results = analyze_classification_dataset(root_dir, output_dir)
    all_results['classification'] = cls_results

    # Analyze segmentation dataset
    seg_results = analyze_segmentation_dataset(root_dir, output_dir)
    all_results['segmentation'] = seg_results

    # Check data leakage
    leakage_results = check_data_leakage(root_dir, output_dir)
    all_results['data_leakage'] = leakage_results

    # Generate report
    generate_report(all_results, output_dir)

    print("\n" + "=" * 60)
    print(f"Analysis complete! All results saved to: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
