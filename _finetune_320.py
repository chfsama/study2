"""
320 分辨率微调实验（基于 S5 UNet 权重初始化）
================================================
背景：历史实验全部在 224×224（BRISC 原图 512×512，肿瘤仅占约 2.6% 像素，
      224 下小目标信息损失明显）。AMP 显存实测：320 batch=4 峰值约 1485MB，2GB 显存可行。

策略：加载 S5（unet_bce_dice_b4，best Dice 0.8579）权重作为初始化，
      在 320×320 上以较低学习率（3e-4）微调，提升肿瘤边界分割精度。

用法（项目根目录）：
    python _finetune_320.py

输出目录：segmentation/checkpoints/unet_bce_dice_b4_s320_ft/
"""

from segmentation.train import get_default_config, SegmentationTrainer


def main():
    config = get_default_config()
    config.update({
        'model_name': 'unet',  # 与 S5 权重结构一致（unet_ds 含辅助头不匹配）
        'init_checkpoint': './segmentation/checkpoints/unet_bce_dice_b4/best_model.pth',
        'img_size': 320,
        'batch_size': 4,        # AMP 实测峰值 ~1485MB，安全
        'num_epochs': 30,       # 微调场景：从 0.8579 起步，15-25 轮足够收敛（50 轮是从零训练的量）
        'learning_rate': 3e-4,  # 微调：低于原 1e-3，避免破坏预训练特征
        'early_stop_patience': 8,  # 8 次评估（=16 轮）无改善即停，尽快出结果
    })
    config['save_dir'] = './segmentation/checkpoints/unet_bce_dice_b4_s320_ft'

    trainer = SegmentationTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
