"""
Brain Tumor Segmentation Training Script
Training and evaluation for U-Net variants on BRISC 2025 segmentation task
"""

import os
import sys
import time
import json
import numpy as np
from pathlib import Path
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt

# 确保项目根目录在 sys.path 中（支持 `python segmentation\train.py` 直接运行）
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from segmentation.dataset import create_segmentation_dataloaders
from segmentation.model import create_segmentation_model


class DiceLoss(nn.Module):
    """Dice Loss for binary segmentation."""

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        # pred: (N, 1, H, W), target: (N, 1, H, W)
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """Combined BCE and Dice Loss."""

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance in segmentation.
    Focuses training on hard examples by down-weighting easy examples.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    Reference: https://arxiv.org/abs/1708.02002
    """

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: Balancing factor for class imbalance (default: 0.25)
            gamma: Focusing parameter (default: 2.0)
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        # pred: (N, 1, H, W), target: (N, 1, H, W)
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')

        prob = torch.sigmoid(pred)
        p_t = prob * target + (1 - prob) * (1 - target)

        focal_factor = (1 - p_t) ** self.gamma

        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)

        focal_loss = alpha_t * focal_factor * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class BCEDiceFocalLoss(nn.Module):
    """Combined BCE + Dice + Focal loss."""

    def __init__(self, bce_weight=0.3, dice_weight=0.5, focal_weight=0.2,
                 focal_alpha=0.25, focal_gamma=2.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        focal_loss = self.focal(pred, target)
        return (self.bce_weight * bce_loss +
                self.dice_weight * dice_loss +
                self.focal_weight * focal_loss)


# =============================================================================
# Hausdorff Distance Metric
# =============================================================================

@torch.no_grad()
def hausdorff_distance(pred_mask, target_mask, max_dist=100.0):
    """
    Compute Hausdorff Distance between predicted and target binary masks.

    HD(A, B) = max(h(A, B), h(B, A))
    where h(A, B) = max_{a in A} min_{b in B} ||a - b||

    Uses distance transform for efficient computation.

    Args:
        pred_mask: Predicted binary mask (N, H, W) or (H, W)
        target_mask: Target binary mask (N, H, W) or (H, W)
        max_dist: Maximum distance to consider (clamp large values)

    Returns:
        Hausdorff distance value
    """
    pred_np = pred_mask.cpu().numpy().astype(np.int32)
    target_np = target_mask.cpu().numpy().astype(np.int32)

    # Handle batched or single
    if pred_np.ndim == 3:
        batch_hd = []
        for i in range(pred_np.shape[0]):
            hd = _compute_hd(pred_np[i], target_np[i], max_dist)
            batch_hd.append(hd)
        return np.mean(batch_hd)
    else:
        return _compute_hd(pred_np, target_np, max_dist)


def _compute_hd(pred, target, max_dist):
    """Compute Hausdorff Distance for a single pair."""
    if pred.sum() == 0 and target.sum() == 0:
        return 0.0
    if pred.sum() == 0 or target.sum() == 0:
        return max_dist

    # Distance transforms
    pred_dt = distance_transform_edt(1 - pred)
    target_dt = distance_transform_edt(1 - target)

    # Directed distances
    h1 = (pred * target_dt).max()
    h2 = (target * pred_dt).max()

    hd = max(h1, h2)
    return min(hd, max_dist)


class SegmentationTrainer:
    """Trainer class for brain tumor segmentation models."""

    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # Create dataloaders
        self.train_loader, self.test_loader = create_segmentation_dataloaders(
            root_dir=config['root_dir'],
            batch_size=config['batch_size'],
            img_size=config['img_size'],
            num_workers=config['num_workers'],
        )

        # Create model
        self.model = create_segmentation_model(
            model_name=config['model_name'],
            in_channels=3,
            out_channels=1,
        ).to(self.device)

        # 可选：从已有 checkpoint 初始化权重（微调场景，如 224 -> 320 分辨率）
        init_ckpt = config.get('init_checkpoint')
        if init_ckpt:
            ckpt = torch.load(init_ckpt, map_location='cpu', weights_only=False)
            state_dict = ckpt.get('model_state_dict', ckpt)
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            print(f"  初始化权重: {init_ckpt}")
            print(f"  (missing={len(missing)}, unexpected={len(unexpected)})")

        # Loss function
        loss_type = config.get('loss_type', 'bce_dice')
        if loss_type == 'bce_dice':
            self.criterion = BCEDiceLoss(
                bce_weight=config.get('bce_weight', 0.5),
                dice_weight=config.get('dice_weight', 0.5),
            )
        elif loss_type == 'focal':
            self.criterion = FocalLoss(
                alpha=config.get('focal_alpha', 0.25),
                gamma=config.get('focal_gamma', 2.0),
            )
        elif loss_type == 'bce_dice_focal':
            self.criterion = BCEDiceFocalLoss(
                bce_weight=config.get('bce_weight', 0.3),
                dice_weight=config.get('dice_weight', 0.5),
                focal_weight=config.get('focal_weight', 0.2),
                focal_alpha=config.get('focal_alpha', 0.25),
                focal_gamma=config.get('focal_gamma', 2.0),
            )
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")
        print(f"  Using loss: {loss_type}")

        # Optimizer
        if config['optimizer'] == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=config['learning_rate'],
                weight_decay=config['weight_decay'],
            )
        else:
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=config['learning_rate'],
                momentum=0.9,
                weight_decay=config['weight_decay'],
            )

        # Learning rate scheduler（patience 按评估轮计，3 次评估无改善即降 lr，抑制后期波动）
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3
        )

        # Training history
        self.history = {
            'train_loss': [],
            'train_dice': [],
            'test_loss': [],
            'test_dice': [],
            'test_iou': [],
            'test_hd': [],  # Hausdorff Distance
        }

        # Best model tracking
        self.best_test_dice = 0.0
        self.no_improve_count = 0
        # 保存目录：未指定时按 模型/损失/batch/分辨率 自动命名（非默认 224 加 _s{size} 后缀，防覆盖）
        save_dir = config.get('save_dir')
        if not save_dir:
            save_dir = (
                f"./segmentation/checkpoints/"
                f"{config['model_name']}_{config['loss_type']}_b{config['batch_size']}"
            )
            if config['img_size'] != 224:
                save_dir += f"_s{config['img_size']}"
            config['save_dir'] = save_dir
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # 提速配置：混合精度 / 测试评估间隔 / 早停
        self.use_amp = config.get('use_amp', True)
        self.eval_interval = config.get('eval_interval', 1)
        self.early_stop_patience = config.get('early_stop_patience', 0)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        print(f"  保存目录: {self.save_dir} | AMP: {'开' if self.use_amp else '关'} | "
              f"评估间隔: {self.eval_interval}轮 | 早停: {self.early_stop_patience}次评估无改善")

    def _compute_metrics(self, pred, target):
        """Compute Dice, IoU and Hausdorff Distance."""
        pred_binary = (torch.sigmoid(pred) > 0.5).float()
        smooth = 1e-6

        intersection = (pred_binary * target).sum()
        union = pred_binary.sum() + target.sum()

        dice = (2.0 * intersection + smooth) / (union + smooth)
        iou = (intersection + smooth) / (union - intersection + smooth)

        # Hausdorff Distance
        hd = hausdorff_distance(pred_binary.squeeze(1), target.squeeze(1))

        return dice.item(), iou.item(), hd

    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        running_dice = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)

            # Forward pass（混合精度）
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.use_amp):
                outputs = self.model(images)

                # Handle deep supervision (UNet++)
                if isinstance(outputs, list):
                    loss = 0.0
                    for out in outputs:
                        loss += self.criterion(out, masks)
                    outputs = outputs[-1]  # Use deepest output for metrics
                else:
                    loss = self.criterion(outputs, masks)

            # Backward pass（GradScaler 防梯度下溢）
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Statistics
            dice, _, _ = self._compute_metrics(outputs.detach().float(), masks)
            running_loss += loss.item()
            running_dice += dice
            num_batches += 1

            if (batch_idx + 1) % 50 == 0:
                print(f"  Batch [{batch_idx + 1}/{len(self.train_loader)}] "
                      f"Loss: {loss.item():.4f}, Dice: {dice:.4f}")

        epoch_loss = running_loss / num_batches
        epoch_dice = running_dice / num_batches
        return epoch_loss, epoch_dice

    @torch.no_grad()
    def evaluate(self, loader):
        """Evaluate the model."""
        self.model.eval()
        running_loss = 0.0
        running_dice = 0.0
        running_iou = 0.0
        running_hd = 0.0
        num_batches = 0

        for batch in loader:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)

            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.use_amp):
                outputs = self.model(images)

                if isinstance(outputs, list):
                    loss = sum(self.criterion(out, masks) for out in outputs) / len(outputs)
                    outputs = outputs[-1]
                else:
                    loss = self.criterion(outputs, masks)

            dice, iou, hd = self._compute_metrics(outputs.float(), masks)
            running_loss += loss.item()
            running_dice += dice
            running_iou += iou
            running_hd += hd
            num_batches += 1

        epoch_loss = running_loss / num_batches
        epoch_dice = running_dice / num_batches
        epoch_iou = running_iou / num_batches
        epoch_hd = running_hd / num_batches
        return epoch_loss, epoch_dice, epoch_iou, epoch_hd

    def plot_training_history(self):
        """Plot training curves."""
        # 非评估轮为 None，转 NaN 让 matplotlib 自动断开曲线
        def _to_nan(lst):
            return [np.nan if v is None else v for v in lst]

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # Loss
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(_to_nan(self.history['test_loss']), label='Test Loss', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Test Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Dice
        axes[0, 1].plot(self.history['train_dice'], label='Train Dice', linewidth=2)
        axes[0, 1].plot(_to_nan(self.history['test_dice']), label='Test Dice', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Dice Coefficient')
        axes[0, 1].set_title('Training and Test Dice')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # IoU
        axes[0, 2].plot(_to_nan(self.history['test_iou']), label='Test IoU', linewidth=2, color='green')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('IoU')
        axes[0, 2].set_title('Test IoU')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)

        # Hausdorff Distance
        axes[1, 0].plot(_to_nan(self.history['test_hd']), label='Test HD', linewidth=2, color='red')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Hausdorff Distance (pixels)')
        axes[1, 0].set_title('Test Hausdorff Distance')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].axis('off')
        axes[1, 2].axis('off')

        plt.tight_layout()
        save_path = self.save_dir / 'training_history.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training history saved to: {save_path}")
        plt.close()

    def train(self):
        """Main training loop."""
        print("\n" + "=" * 60)
        print("Starting Segmentation Training")
        print("=" * 60)
        print(f"Model: {self.config['model_name']}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Test samples: {len(self.test_loader.dataset)}")
        print(f"Batch size: {self.config['batch_size']}")
        print(f"Learning rate: {self.config['learning_rate']}")
        print(f"Number of epochs: {self.config['num_epochs']}")
        print("=" * 60 + "\n")

        start_time = time.time()

        for epoch in range(1, self.config['num_epochs'] + 1):
            print(f"\nEpoch [{epoch}/{self.config['num_epochs']}]")
            print("-" * 40)

            # Train
            train_loss, train_dice = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            self.history['train_dice'].append(train_dice)

            # 按 eval_interval 间隔评估测试集（省时）
            if epoch % self.eval_interval == 0:
                test_loss, test_dice, test_iou, test_hd = self.evaluate(self.test_loader)
                self.history['test_loss'].append(test_loss)
                self.history['test_dice'].append(test_dice)
                self.history['test_iou'].append(test_iou)
                self.history['test_hd'].append(test_hd)

                # Update learning rate
                self.scheduler.step(test_loss)

                print(f"  Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f}")
                print(f"  Test Loss:  {test_loss:.4f} | Test Dice:  {test_dice:.4f} | "
                      f"Test IoU: {test_iou:.4f} | Test HD: {test_hd:.2f}")

                # Save best model + 早停计数
                if test_dice > self.best_test_dice:
                    self.best_test_dice = test_dice
                    self.no_improve_count = 0
                    self.save_checkpoint(epoch, is_best=True)
                    print(f"  *** New best model! Test Dice: {test_dice:.4f} ***")
                else:
                    self.no_improve_count += 1

                # Early stopping
                if (self.early_stop_patience > 0
                        and self.no_improve_count >= self.early_stop_patience):
                    print(f"\nEarly stopping at epoch {epoch} "
                          f"({self.no_improve_count} 次评估无改善)")
                    break
            else:
                # 非评估轮：测试指标占位（绘图时断开）
                self.history['test_loss'].append(None)
                self.history['test_dice'].append(None)
                self.history['test_iou'].append(None)
                self.history['test_hd'].append(None)
                print(f"  Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f} "
                      f"(第 {epoch + 1} 轮评估)")

            if epoch % 20 == 0:
                self.save_checkpoint(epoch, is_best=False)

        elapsed_time = time.time() - start_time
        print(f"\n{'=' * 60}")
        print(f"Training completed in {elapsed_time / 60:.2f} minutes")
        print(f"Best test Dice: {self.best_test_dice:.4f}")
        print(f"{'=' * 60}\n")

        self.final_evaluation()

    def final_evaluation(self):
        """Final evaluation and report generation."""
        print("\nFinal Evaluation on Test Set")
        print("-" * 40)

        best_model_path = self.save_dir / 'best_model.pth'
        if best_model_path.exists():
            checkpoint = torch.load(best_model_path)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded best model from epoch {checkpoint['epoch']}")

        test_loss, test_dice, test_iou, test_hd = self.evaluate(self.test_loader)

        print(f"\nFinal Results:")
        print(f"  Loss: {test_loss:.4f}")
        print(f"  Dice: {test_dice:.4f}")
        print(f"  IoU:  {test_iou:.4f}")
        print(f"  HD:   {test_hd:.2f} pixels")

        # Save results
        results = {
            'test_loss': test_loss,
            'test_dice': test_dice,
            'test_iou': test_iou,
            'test_hd': test_hd,
            'best_test_dice': self.best_test_dice,
            'config': {k: str(v) if not isinstance(v, (int, float, bool, str))
                       else v for k, v in self.config.items()},
        }
        results_path = self.save_dir / 'evaluation_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {results_path}")

        self.plot_training_history()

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
            'config': self.config,
            'best_test_dice': self.best_test_dice,
        }

        if is_best:
            save_path = self.save_dir / 'best_model.pth'
        else:
            save_path = self.save_dir / f'checkpoint_epoch_{epoch}.pth'

        torch.save(checkpoint, save_path)
        print(f"  Checkpoint saved: {save_path}")


def get_default_config():
    """Get default training configuration for segmentation."""
    config = {
        'root_dir': '.',
        'save_dir': None,  # None=由 Trainer 按 模型/损失/batch/分辨率 自动命名（非 224 加 _s{size} 后缀）
        'init_checkpoint': None,  # 可选：从已有权重初始化（如 224->320 微调），None=从零训练
        'model_name': 'unet_ds',  # 深监督 UNet：辅助头加速浅层收敛，50 轮≈原 80 轮效果；增强已加强（affine+强 jitter）
        'batch_size': 4,  # 2GB 显存限制：unet 训练安全值（batch=8 前向即 2.1GB OOM）
        'img_size': 224,
        'num_epochs': 50,  # 80 轮太长（~5h）；focal 效果消融 50 轮即可判断，有效再精训
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'optimizer': 'adam',
        'num_workers': 2,  # 数据加载并行（Windows spawn 安全：main 有 __main__ 保护）
        'bce_weight': 0.5,  # bce_dice 下生效（focal 消融已证伪：同轮次持平）
        'dice_weight': 0.5,
        'loss_type': 'bce_dice',  # 'bce_dice', 'focal', or 'bce_dice_focal'
        'focal_alpha': 0.25,
        'focal_gamma': 2.0,
        'focal_weight': 0.2,
        # 提速配置
        'use_amp': True,  # 混合精度训练（MX570 Ampere 支持，约 2x 加速）
        'eval_interval': 2,  # 每 N 轮评估一次测试集（省时，曲线缺口自动断开）
        'early_stop_patience': 15,  # 评估轮无改善即早停（0=关闭）
    }
    return config


def main():
    config = get_default_config()
    # config['model_name'] = 'attention_unet'
    # config['batch_size'] = 16

    trainer = SegmentationTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
