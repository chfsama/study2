"""
分类模型调优训练脚本
运行调优后的训练管线（验证集划分 + warmup/cosine + 早停 + AMP + 梯度裁剪）

用法:
    python run_cls_training.py                                  # 默认 EfficientNet-B0
    python run_cls_training.py --model resnet18                 # ResNet18
    python run_cls_training.py --model efficientnet_bx --variant b1
    python run_cls_training.py --model swin --variant swin_t --batch-size 4
    python run_cls_training.py --model vit --variant vit_b_16 --batch-size 2
    python run_cls_training.py --freeze --unfreeze-epoch 5      # 分层解冻
    python run_cls_training.py --epochs 30 --lr 5e-4
"""
import argparse
import sys
from pathlib import Path

# 将项目根目录加入 sys.path（兼容从任意目录启动）
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from classification.train import BrainTumorTrainer, get_default_config


def main():
    parser = argparse.ArgumentParser(description='分类模型调优训练')
    parser.add_argument('--model', default='efficientnet_b0',
                        help='模型名: custom_cnn / resnet18 / efficientnet_b0 / '
                             'efficientnet_bx / vit / swin / convnext')
    parser.add_argument('--variant', default=None,
                        help='模型变体: b0-b4 / vit_b_16 / swin_t / convnext_tiny 等')
    parser.add_argument('--batch-size', type=int, default=None, help='批次大小')
    parser.add_argument('--epochs', type=int, default=None, help='训练轮数')
    parser.add_argument('--lr', type=float, default=None, help='学习率')
    parser.add_argument('--save-dir', default=None, help='checkpoint 保存目录')
    parser.add_argument('--aug-level', default=None, choices=['standard', 'strong'],
                        help='数据增强强度')
    parser.add_argument('--freeze', action='store_true', help='冻结骨干只训练分类头')
    parser.add_argument('--unfreeze-epoch', type=int, default=0,
                        help='冻结训练时解冻全部层的轮次（0=全程冻结）')
    parser.add_argument('--width-mult', type=float, default=None,
                        help='EfficientNet 宽度缩放（efficientnet_lite，如 0.6/0.5）')
    parser.add_argument('--depth-mult', type=float, default=None,
                        help='EfficientNet 深度缩放（efficientnet_lite，如 0.75/1.0）')
    args = parser.parse_args()

    config = get_default_config()

    # 应用命令行配置
    config['model_name'] = args.model
    if args.variant:
        config['variant'] = args.variant
    if args.batch_size:
        config['batch_size'] = args.batch_size
    if args.epochs:
        config['num_epochs'] = args.epochs
    if args.lr:
        config['learning_rate'] = args.lr
    if args.aug_level:
        config['aug_level'] = args.aug_level
    if args.width_mult:
        config['width_mult'] = args.width_mult
    if args.depth_mult:
        config['depth_mult'] = args.depth_mult
    if args.freeze:
        config['freeze_backbone'] = True
        config['unfreeze_epoch'] = args.unfreeze_epoch
    if args.save_dir:
        config['save_dir'] = args.save_dir
    else:
        # 自动按模型名 + 变体命名保存目录
        suffix = args.variant if args.variant else args.model
        if args.width_mult:
            suffix = f"{suffix}_w{args.width_mult}"
        if args.depth_mult:
            suffix = f"{suffix}_d{args.depth_mult}"
        config['save_dir'] = f'./classification/checkpoints/{suffix}'

    print(f"\n>>> 训练配置: model={config['model_name']} "
          f"variant={config.get('variant', '-')} batch={config['batch_size']} "
          f"epochs={config['num_epochs']} lr={config['learning_rate']}")
    print(f">>> 保存目录: {config['save_dir']}\n")

    trainer = BrainTumorTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
