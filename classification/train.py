"""
Brain Tumor Classification Training Script
Training and evaluation pipeline for BRISC 2025 dataset
"""

import os
import time
import json
import numpy as np
from contextlib import nullcontext
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split
from torch.optim.lr_scheduler import (
    ReduceLROnPlateau, LinearLR, CosineAnnealingLR, SequentialLR,
)
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

from classification.dataset import BrainTumorDataset, get_transforms
from classification.model import create_model


class BrainTumorTrainer:
    """
    Trainer class for brain tumor classification models.
    Handles training, validation, and evaluation.
    """

    def __init__(self, config):
        """
        Args:
            config: Dictionary containing training configuration
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # 创建数据集（带验证集划分，避免用测试集选模型）
        aug_level = config.get('aug_level', 'standard')
        train_dataset = BrainTumorDataset(
            root_dir=config['root_dir'], split='train',
            transform=get_transforms('train', config['img_size'], aug_level)
        )
        test_dataset = BrainTumorDataset(
            root_dir=config['root_dir'], split='test',
            transform=get_transforms('test', config['img_size'])
        )
        self.class_names = train_dataset.class_names

        # 从训练集划分验证集（val_ratio=0 时禁用）
        self.val_loader = None
        val_ratio = config.get('val_ratio', 0.0)
        if val_ratio > 0:
            val_size = int(len(train_dataset) * val_ratio)
            train_size = len(train_dataset) - val_size
            train_subset, val_dataset = random_split(
                train_dataset, [train_size, val_size]
            )
            self.train_dataset = train_subset
            self.train_loader = self._build_loader(
                train_subset, use_weighted_sampler=True
            )
            self.val_loader = self._build_loader(val_dataset)
            print(f"验证集: {len(val_dataset)} 张 (占训练集 {val_ratio:.0%})")
        else:
            self.train_dataset = train_dataset
            self.train_loader = self._build_loader(
                train_dataset, use_weighted_sampler=True
            )
        self.test_loader = self._build_loader(test_dataset)

        # Create model（支持 variant 参数，如 efficientnet_bx 的 b1/b2、swin 的 swin_t；
        # efficientnet_lite 支持 width_mult/depth_mult 复合缩放）
        model_kwargs = {}
        if config.get('variant'):
            model_kwargs['variant'] = config['variant']
        if config.get('width_mult'):
            model_kwargs['width_mult'] = config['width_mult']
        if config.get('depth_mult'):
            model_kwargs['depth_mult'] = config['depth_mult']
        self.model = create_model(
            model_name=config['model_name'],
            num_classes=len(self.class_names),
            pretrained=config.get('pretrained', True),
            **model_kwargs
        ).to(self.device)

        # 可选：冻结骨干网络（只训练分类头，迁移学习常用策略）
        if config.get('freeze_backbone', False):
            self._freeze_backbone()

        # Loss function with class weights
        class_weights = train_dataset.get_class_weights().to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        # Optimizer（在冻结之后创建，只优化可训练参数）
        if config['optimizer'] == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=config['learning_rate'],
                weight_decay=config['weight_decay']
            )
        else:
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=config['learning_rate'],
                momentum=0.9,
                weight_decay=config['weight_decay']
            )

        # 学习率调度器：warmup + cosine 退火（或 plateau 兼容模式）
        warmup_epochs = config.get('warmup_epochs', 0)
        if config.get('scheduler', 'warmup_cosine') == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5
            )
        elif warmup_epochs > 0:
            warmup = LinearLR(self.optimizer, start_factor=0.1, total_iters=warmup_epochs)
            cosine = CosineAnnealingLR(
                self.optimizer, T_max=config['num_epochs'] - warmup_epochs
            )
            self.scheduler = SequentialLR(
                self.optimizer, [warmup, cosine], milestones=[warmup_epochs]
            )
        else:
            self.scheduler = CosineAnnealingLR(
                self.optimizer, T_max=config['num_epochs']
            )

        # 混合精度训练（需 CUDA GPU，CPU 上自动禁用）
        self.use_amp = config.get('use_amp', False) and torch.cuda.is_available()
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        self.grad_clip = config.get('grad_clip', 0.0)

        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'test_loss': [],
            'test_acc': []
        }

        # Best model tracking
        self.best_test_acc = 0.0
        self.no_improve_count = 0  # 早停计数器
        self.save_dir = Path(config['save_dir'])
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _build_loader(self, dataset, shuffle=False, use_weighted_sampler=False):
        """构建 DataLoader，可选加权采样（处理类别不平衡）。"""
        batch_size = self.config['batch_size']
        num_workers = self.config['num_workers']

        if use_weighted_sampler:
            # 获取该数据集对应的类别权重
            if isinstance(dataset, torch.utils.data.Subset):
                class_weights = dataset.dataset.get_class_weights()
                labels = [dataset.dataset.samples[i]['label'] for i in dataset.indices]
            else:
                class_weights = dataset.get_class_weights()
                labels = [s['label'] for s in dataset.samples]
            sample_weights = [class_weights[label].item() for label in labels]
            sampler = WeightedRandomSampler(
                sample_weights, len(sample_weights), replacement=True
            )
            return DataLoader(
                dataset, batch_size=batch_size, sampler=sampler,
                num_workers=num_workers, pin_memory=True, drop_last=True
            )
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, pin_memory=True
        )

    def _freeze_backbone(self):
        """冻结骨干网络参数，只保留分类头可训练。"""
        frozen_count = 0
        trainable_count = 0
        for name, param in self.model.named_parameters():
            if 'fc' in name or 'classifier' in name or 'head' in name:
                param.requires_grad = True
                trainable_count += param.numel()
            else:
                param.requires_grad = False
                frozen_count += param.numel()
        print(f"骨干已冻结: {frozen_count:,} 参数 | 可训练(分类头): {trainable_count:,} 参数")

    def _unfreeze_all(self):
        """解冻全部层，并把新解冻的参数加入优化器。"""
        frozen_params = [p for p in self.model.parameters() if not p.requires_grad]
        if frozen_params:
            for p in frozen_params:
                p.requires_grad = True
            self.optimizer.add_param_group({'params': frozen_params})
            print(f"已解冻 {len(frozen_params)} 个参数组，全部加入优化器")

    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        # 混合精度上下文（CPU 上为 no-op）
        autocast_ctx = (
            torch.amp.autocast('cuda', enabled=True)
            if self.use_amp else nullcontext()
        )

        for batch_idx, batch in enumerate(self.train_loader):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            with autocast_ctx:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            # Backward pass and optimization（AMP 需配合 GradScaler）
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                self.optimizer.step()

            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += images.size(0)

            # Print progress
            if (batch_idx + 1) % 50 == 0:
                print(f"  Batch [{batch_idx + 1}/{len(self.train_loader)}] "
                      f"Loss: {loss.item():.4f}")

        epoch_loss = running_loss / total_samples
        epoch_acc = correct_predictions / total_samples

        return epoch_loss, epoch_acc

    @torch.no_grad()
    def evaluate(self, loader):
        """Evaluate the model on a dataset."""
        self.model.eval()
        running_loss = 0.0
        all_predictions = []
        all_labels = []

        for batch in loader:
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        epoch_loss = running_loss / len(loader.dataset)
        epoch_acc = accuracy_score(all_labels, all_predictions)

        return epoch_loss, epoch_acc, np.array(all_predictions), np.array(all_labels)

    def plot_training_history(self):
        """Plot training and validation curves."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 优先绘制验证集曲线（若划分了 val 集）
        use_val = len(self.history.get('val_loss', [])) > 0
        eval_name = 'Validation' if use_val else 'Test'
        eval_loss_key = 'val_loss' if use_val else 'test_loss'
        eval_acc_key = 'val_acc' if use_val else 'test_acc'

        # Loss curve
        axes[0].plot(self.history['train_loss'], label='Training Loss', linewidth=2)
        axes[0].plot(self.history[eval_loss_key], label=f'{eval_name} Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training and Validation Loss', fontsize=14)
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)

        # Accuracy curve
        axes[1].plot(self.history['train_acc'], label='Training Accuracy', linewidth=2)
        axes[1].plot(self.history[eval_acc_key], label=f'{eval_name} Accuracy', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy (%)', fontsize=12)
        axes[1].set_title('Training and Validation Accuracy', fontsize=14)
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = self.save_dir / 'training_history.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training history plot saved to: {save_path}")
        plt.close()

    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        plt.imshow(cm, interpolation='nearest', cmap='Blues')
        plt.colorbar()
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title('Confusion Matrix', fontsize=14)
        
        # Add text annotations manually
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        plt.xticks(range(len(self.class_names)), self.class_names, rotation=45)
        plt.yticks(range(len(self.class_names)), self.class_names)
        plt.tight_layout()

        save_path = self.save_dir / 'confusion_matrix.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix plot saved to: {save_path}")
        plt.close()

    def train(self):
        """Main training loop."""
        print("\n" + "="*60)
        print("Starting Training")
        print("="*60)
        print(f"Model: {self.config['model_name']}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader is not None:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Test samples: {len(self.test_loader.dataset)}")
        print(f"Batch size: {self.config['batch_size']}")
        print(f"Learning rate: {self.config['learning_rate']}")
        print(f"Number of epochs: {self.config['num_epochs']}")
        print("="*60 + "\n")

        start_time = time.time()

        for epoch in range(1, self.config['num_epochs'] + 1):
            print(f"\nEpoch [{epoch}/{self.config['num_epochs']}]")
            print("-" * 40)

            # 可选：分层解冻（冻结训练到指定轮次后解冻全部层）
            unfreeze_epoch = self.config.get('unfreeze_epoch', 0)
            if (self.config.get('freeze_backbone', False)
                    and unfreeze_epoch > 0 and epoch == unfreeze_epoch):
                self._unfreeze_all()
                print(f"  >>> 已解冻全部层 (epoch {epoch})")

            # Train
            print("Training...")
            train_loss, train_acc = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)

            # Evaluate on validation set（优先）或 test set
            eval_loader = self.val_loader if self.val_loader is not None else self.test_loader
            print("Evaluating...")
            eval_loss, eval_acc, y_pred, y_true = self.evaluate(eval_loader)
            if self.val_loader is not None:
                self.history['val_loss'].append(eval_loss)
                self.history['val_acc'].append(eval_acc)
            else:
                self.history['test_loss'].append(eval_loss)
                self.history['test_acc'].append(eval_acc)

            # Update learning rate（plateau 模式传入 loss，其余直接 step）
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(eval_loss)
            else:
                self.scheduler.step()

            # Print epoch summary
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"\n  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Eval Loss:  {eval_loss:.4f} | Eval Acc:  {eval_acc:.4f}")
            print(f"  LR: {current_lr:.2e}")

            # Save best model
            if eval_acc > self.best_test_acc:
                self.best_test_acc = eval_acc
                self.no_improve_count = 0
                self.save_checkpoint(epoch, is_best=True)
                print(f"  *** New best model! Eval Acc: {eval_acc:.4f} ***")
            else:
                self.no_improve_count += 1

            # Save regular checkpoint every 10 epochs
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, is_best=False)

            # Early stopping
            early_stop_patience = self.config.get('early_stop_patience', 0)
            if early_stop_patience > 0 and self.no_improve_count >= early_stop_patience:
                print(f"\n  *** Early stopping at epoch {epoch} "
                      f"(no improvement for {early_stop_patience} epochs) ***")
                break

        elapsed_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Training completed in {elapsed_time/60:.2f} minutes")
        print(f"Best test accuracy: {self.best_test_acc:.4f}")
        print(f"{'='*60}\n")

        # Final evaluation and visualization
        self.final_evaluation()

    def final_evaluation(self):
        """Perform final evaluation and generate reports."""
        print("\nFinal Evaluation on Test Set")
        print("-" * 40)

        # Load best model
        best_model_path = self.save_dir / 'best_model.pth'
        if best_model_path.exists():
            checkpoint = torch.load(best_model_path)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded best model from epoch {checkpoint['epoch']}")

        # Evaluate
        test_loss, test_acc, y_pred, y_true = self.evaluate(self.test_loader)

        # Classification report
        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            digits=4
        )
        print("\nClassification Report:")
        print(report)

        # Save report
        report_path = self.save_dir / 'classification_report.txt'
        with open(report_path, 'w') as f:
            f.write(report)
        print(f"\nClassification report saved to: {report_path}")

        # Plot confusion matrix
        self.plot_confusion_matrix(y_true, y_pred)

        # Plot training history
        self.plot_training_history()

        # Save training history as JSON
        history_path = self.save_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to: {history_path}")

    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
            'class_names': self.class_names,
            'best_test_acc': self.best_test_acc,
        }

        if is_best:
            save_path = self.save_dir / 'best_model.pth'
        else:
            save_path = self.save_dir / f'checkpoint_epoch_{epoch}.pth'

        torch.save(checkpoint, save_path)
        print(f"  Checkpoint saved: {save_path}")


def get_default_config():
    """Get default training configuration."""
    return {
        'root_dir': '.',
        'save_dir': './classification/checkpoints/efficientnet_b0',
        'model_name': 'efficientnet_b0',  # Options: 'custom_cnn', 'resnet18', 'efficientnet_b0'
        'batch_size': 8,
        'img_size': 224,
        'num_epochs': 20,
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'optimizer': 'adam',  # Options: 'adam', 'sgd'
        'num_workers': 0,  # Windows 兼容
        'pretrained': True,
        # === 调优参数 ===
        'val_ratio': 0.15,          # 从训练集划分验证集比例（0=禁用，直接评估 test）
        'aug_level': 'standard',    # 数据增强强度: 'standard' / 'strong'
        'scheduler': 'warmup_cosine',  # 调度器: 'warmup_cosine' / 'plateau'
        'warmup_epochs': 2,         # 学习率预热轮数
        'early_stop_patience': 8,   # 早停耐心值（0=禁用）
        'use_amp': True,            # 混合精度训练（需 GPU，CPU 上自动禁用）
        'grad_clip': 1.0,           # 梯度裁剪阈值（0=禁用）
        'freeze_backbone': False,   # 是否冻结骨干只训分类头
        'unfreeze_epoch': 0,        # 冻结训练时解冻全部层的轮次（0=全程冻结）
    }


def main():
    """Main entry point."""
    # Get configuration
    config = get_default_config()

    # 根据模型名自动设置保存目录（保证各模型 checkpoint 分开存放）
    config['save_dir'] = f"./classification/checkpoints/{config['model_name']}"

    # 你可以在此覆盖任意配置
    # config['model_name'] = 'resnet18'
    # config['batch_size'] = 16
    # config['num_epochs'] = 30
    # config['aug_level'] = 'strong'
    # config['freeze_backbone'] = True
    # config['unfreeze_epoch'] = 5

    # Create trainer and start training
    trainer = BrainTumorTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
