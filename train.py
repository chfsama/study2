"""
Brain Tumor Classification Training Script
Training and evaluation pipeline for BRISC 2025 dataset
"""

import os
import time
import json
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

from dataset import create_dataloaders
from model import create_model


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

        # Create dataloaders
        self.train_loader, self.test_loader, self.class_names = create_dataloaders(
            root_dir=config['root_dir'],
            batch_size=config['batch_size'],
            img_size=config['img_size'],
            num_workers=config['num_workers']
        )

        # Create model
        self.model = create_model(
            model_name=config['model_name'],
            num_classes=len(self.class_names),
            pretrained=config.get('pretrained', True)
        ).to(self.device)

        # Loss function with class weights
        class_weights = self.train_loader.dataset.get_class_weights().to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        # Optimizer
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

        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )

        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'test_loss': [],
            'test_acc': []
        }

        # Best model tracking
        self.best_test_acc = 0.0
        self.save_dir = Path(config['save_dir'])
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        for batch_idx, batch in enumerate(self.train_loader):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)

            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Backward pass and optimization
            self.optimizer.zero_grad()
            loss.backward()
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

        # Loss curve
        axes[0].plot(self.history['train_loss'], label='Training Loss', linewidth=2)
        axes[0].plot(self.history['test_loss'], label='Test Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training and Test Loss', fontsize=14)
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)

        # Accuracy curve
        axes[1].plot(self.history['train_acc'], label='Training Accuracy', linewidth=2)
        axes[1].plot(self.history['test_acc'], label='Test Accuracy', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy (%)', fontsize=12)
        axes[1].set_title('Training and Test Accuracy', fontsize=14)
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
        print(f"Test samples: {len(self.test_loader.dataset)}")
        print(f"Batch size: {self.config['batch_size']}")
        print(f"Learning rate: {self.config['learning_rate']}")
        print(f"Number of epochs: {self.config['num_epochs']}")
        print("="*60 + "\n")

        start_time = time.time()

        for epoch in range(1, self.config['num_epochs'] + 1):
            print(f"\nEpoch [{epoch}/{self.config['num_epochs']}]")
            print("-" * 40)

            # Train
            print("Training...")
            train_loss, train_acc = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)

            # Evaluate
            print("Evaluating...")
            test_loss, test_acc, y_pred, y_true = self.evaluate(self.test_loader)
            self.history['test_loss'].append(test_loss)
            self.history['test_acc'].append(test_acc)

            # Update learning rate
            self.scheduler.step(test_loss)

            # Print epoch summary
            print(f"\n  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Test Loss:  {test_loss:.4f} | Test Acc:  {test_acc:.4f}")

            # Save best model
            if test_acc > self.best_test_acc:
                self.best_test_acc = test_acc
                self.save_checkpoint(epoch, is_best=True)
                print(f"  *** New best model! Test Acc: {test_acc:.4f} ***")

            # Save regular checkpoint every 10 epochs
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, is_best=False)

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
        'save_dir': './checkpoints',
        'model_name': 'efficientnet_b0',  # Options: 'custom_cnn', 'resnet18', 'efficientnet_b0'
        'batch_size': 8,
        'img_size': 224,
        'num_epochs': 20,
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'optimizer': 'adam',  # Options: 'adam', 'sgd'
        'num_workers': 0,  # Changed to 0 for Windows compatibility
        'pretrained': True,
    }


def main():
    """Main entry point."""
    # Get configuration
    config = get_default_config()

    # You can override config here
    # config['model_name'] = 'resnet18'
    # config['batch_size'] = 16
    # config['num_epochs'] = 30

    # Create trainer and start training
    trainer = BrainTumorTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
