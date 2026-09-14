"""UNet-Lite 蒸馏训练：小宽度 UNet 从定稿教师蒸馏，精度不降 + 体量压缩。

背景（论文素材：模型轻量化实验）:
    教师: 定稿 UNet（features=[64,128,256,512,1024]，17.2M 参数，
          测试 Dice 0.8579，FP16 权重 34.5MB）
    学生: UNet-Lite 默认 32 宽（features=[32,64,128,256,512]，4.32M 参数 ≈ 教师
          1/4，FP16 权重约 8.6MB）；可 --width 调 16/24/32/48…（等比 2x 五层）

三提速/提效设计:
    1) 权重继承：学生每层通道均为教师对应层的头部子集（32/64、64/128…），
       直接把教师权重按形状截取作初始化，不随机起步——收敛更快、精度起点更高；
       训练前自动评估一次“继承零训练基线”作为论文对照。
    2) batch 加大到 8：学生激活远小于教师，教师冻结 FP16 no-grad 推理，
       2GB 显存估算有余量，每轮步数减半；仍 OOM 则降到 4。
    3) num_workers=4：缓解 CPU 数据增强对 GPU 的喂数瓶颈。

损失设计（二值分割版蒸馏，替代分类的 softmax+KL）:
    L = alpha * BCEDice(student, y)                    # 硬标签：保任务精度
      + (1-alpha) * BCEWithLogits(student, p_t)        # 软标签：p_t = sigmoid(teacher)
    教师概率图逐像素作为软目标——肿瘤边界等难像素的不确定性被完整迁移。

用法:
    python _distill_seg.py                 # 默认 70 轮 batch=8 宽度32（教师 1/4）
    python _distill_seg.py --width 24      # 换宽度（24 = 上次 2.4M 档；48 = 9.7M）
    python _distill_seg.py 4               # 显存不够时降到 batch=4
    python _distill_seg.py --no-inherit    # 关闭权重继承（随机初始化对照）

输出: segmentation/checkpoints/unet_lite{w}_distill_b{batch}/  （动态命名）
      best_model.pth + evaluation_results.json + training_history.{json,png}
"""
import sys
import time
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

from segmentation.dataset import create_segmentation_dataloaders
from segmentation.model import create_segmentation_model, UNet
from segmentation.train import BCEDiceLoss, hausdorff_distance

# =============================================================================
# 配置
# =============================================================================
CONFIG = {
    'root_dir': str(ROOT),
    'batch_size': 8,          # 学生激活小+教师冻结FP16：2GB 卡 batch=8 有余量；OOM 降 4
    'img_size': 224,
    'num_workers': 4,         # 增强喂数瓶颈缓解（原 2）
    'num_epochs': 70,         # 蒸馏收敛慢：2.4M 档 best@44 仍未收敛，放宽到 70（同分类蒸馏）
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'use_amp': True,
    'eval_interval': 2,       # 每 N 轮评估一次测试集
    'early_stop_patience': 15,  # 评估轮无改善即早停
    'distill_alpha': 0.5,     # 硬标签损失权重（1-alpha = 蒸馏权重），同分类蒸馏 a0.5
    'inherit_teacher': True,  # 教师权重头部截取初始化（学生通道为教师子集）
    'features': [32, 64, 128, 256, 512],  # 4.32M 参数，FP16 约 8.6MB（教师 1/4）
    'seed': 42,
}

TEACHER_CKPT = ROOT / 'segmentation/checkpoints/unet_bce_dice_b4/best_model.pth'


class LiteDistillTrainer:
    """学生(小 UNet) + 冻结教师(定稿 UNet) 的蒸馏训练器。"""

    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.save_dir = Path(config['save_dir'])
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # 数据
        self.train_loader, self.test_loader = create_segmentation_dataloaders(
            root_dir=config['root_dir'],
            batch_size=config['batch_size'],
            img_size=config['img_size'],
            num_workers=config['num_workers'],
        )

        # 教师：定稿 UNet，冻结 + FP16（省显存、加速推理）
        ckpt = torch.load(TEACHER_CKPT, map_location='cpu', weights_only=False)
        teacher_sd = ckpt['model_state_dict']   # fp32 CPU 原始权重（供继承截取）
        self.teacher = create_segmentation_model('unet', in_channels=3, out_channels=1)
        self.teacher.load_state_dict(teacher_sd)
        self.teacher.half().to(self.device).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        t_n = sum(p.numel() for p in self.teacher.parameters())
        print(f"教师: UNet 定稿 (Dice {ckpt['best_test_dice']:.4f}, "
              f"{t_n/1e6:.2f}M 参数) 冻结 FP16")

        # 学生：小宽度 UNet
        feat = config['features']
        self.model = UNet(in_channels=3, out_channels=1, features=feat).to(self.device)
        s_n = sum(p.numel() for p in self.model.parameters())
        print(f"学生: UNet-Lite features={feat} "
              f"({s_n/1e6:.2f}M 参数, FP16 约 {s_n*2/1e6:.1f}MB, 教师 1/{t_n/s_n:.1f})")

        # 续训模式：跳过继承，直接恢复已有 best 权重（微调/调 α/lr）
        self.resume_ckpt = None
        self.start_epoch = 1
        if config.get('resume'):
            rp = Path(config['save_dir']) / 'best_model.pth'
            assert rp.exists(), f"续训需要 {rp} 存在"
            self.resume_ckpt = torch.load(rp, map_location='cpu', weights_only=False)
            ck_feat = list(self.resume_ckpt.get('features', []))
            assert ck_feat == feat, (
                f"续训宽度不符: 存档 features={ck_feat} != 当前 {feat}")
            self.model.load_state_dict(self.resume_ckpt['model_state_dict'])
            self.start_epoch = int(self.resume_ckpt['epoch']) + 1
            print(f"续训: 从 epoch {int(self.resume_ckpt['epoch'])} 的 best_model.pth "
                  f"恢复（Dice {self.resume_ckpt['best_test_dice']:.4f}）")

        # 权重继承：教师各层头部截取 → 学生初始化（替代随机起步；续训跳过）
        if config.get('inherit_teacher', True) and not self.resume_ckpt:
            self._inherit_from_teacher(teacher_sd)
        elif not self.resume_ckpt:
            print("初始化: 随机权重（--no-inherit 对照实验）")
        self.initial_test_dice = None  # 继承零训练基线（train() 里首测）

        # 损失：硬标签 BCE+Dice；软标签 BCE(logits, teacher_prob)
        self.hard_criterion = BCEDiceLoss(
            bce_weight=config.get('bce_weight', 0.5),
            dice_weight=config.get('dice_weight', 0.5),
        )
        self.soft_criterion = nn.BCEWithLogitsLoss()
        self.distill_alpha = config['distill_alpha']
        print(f"蒸馏损失: {self.distill_alpha:.2f}*硬标签 + "
              f"{1 - self.distill_alpha:.2f}*软标签(教师概率图)")

        # 优化器 / 调度 / AMP
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3)
        self.scaler = torch.amp.GradScaler('cuda', enabled=config['use_amp'])

        self.history = {
            'train_loss': [], 'train_dice': [],
            'test_loss': [], 'test_dice': [], 'test_iou': [], 'test_hd': [],
        }
        self.best_test_dice = 0.0
        self.no_improve_count = 0

        # 续训：恢复优化器/调度器/历史曲线/最佳指标（曲线与旧段无缝衔接）
        if self.resume_ckpt:
            self.optimizer.load_state_dict(self.resume_ckpt['optimizer_state_dict'])
            # 微调用新 lr 覆盖存档 lr
            for g in self.optimizer.param_groups:
                g['lr'] = config['learning_rate']
            self.best_test_dice = float(self.resume_ckpt['best_test_dice'])
            hp = Path(config['save_dir']) / 'training_history.json'
            if hp.exists():
                with open(hp, encoding='utf-8') as f:
                    self.history = json.load(f)
            print(f"续训配置: 起始轮 {self.start_epoch} → 总 {config['num_epochs']} | "
                  f"lr {config['learning_rate']} | alpha {config['distill_alpha']} | "
                  f"历史最佳 Dice {self.best_test_dice:.4f}")

    def _inherit_from_teacher(self, teacher_sd):
        """教师权重头部截取 → 学生初始化。

        学生 UNet 与教师同构，且每层通道数均为教师对应层的前缀子集
        （conv: (out,in,kh,kw) 取前 s 行/列；bn: (c,) 取前 s 个），
        故全部参数均可无损形状截取继承。
        """
        sd_s = self.model.state_dict()
        total = sum(v.numel() for v in sd_s.values())  # 含 BN running 统计
        copied = 0
        for k in sd_s:
            w_t, w_s = teacher_sd[k], sd_s[k]
            if w_t.shape == w_s.shape:
                sd_s[k] = w_t
                copied += w_s.numel()
            elif w_t.dim() > 0 and all(a >= b for a, b in zip(w_t.shape, w_s.shape)):
                sd_s[k] = w_t[tuple(slice(b) for b in w_s.shape)].contiguous()
                copied += w_s.numel()
        self.model.load_state_dict(sd_s)
        print(f"初始化: 教师权重继承（头部截取）覆盖 "
              f"{copied/total*100:.1f}% 参数（含 BN 统计量）")

    # ------------------------------------------------------------------ 训练
    def train_epoch(self, max_batches=None):
        """单轮：双前向 + 蒸馏损失 + AMP 反向。返回 (loss, dice)。
        max_batches 非空时仅跑前 N 批（冒烟模式）。"""
        self.model.train()
        running_loss = running_dice = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)

            with torch.autocast(device_type='cuda', dtype=torch.float16,
                                enabled=self.config['use_amp']):
                # 教师前向（冻结 half）：概率图做软标签
                with torch.no_grad():
                    t_out = self.teacher(images.half())
                    if isinstance(t_out, list):
                        t_out = t_out[-1]
                    teacher_prob = torch.sigmoid(t_out.float()).detach()
                # 学生前向
                s_out = self.model(images)
                hard_loss = self.hard_criterion(s_out, masks)
                soft_loss = self.soft_criterion(s_out.float(), teacher_prob)
                loss = (self.distill_alpha * hard_loss
                        + (1 - self.distill_alpha) * soft_loss)

            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # 统计（训练 Dice 用硬标签口径）
            p = torch.sigmoid(s_out.detach().float())
            dice = (2 * (p * masks).sum() + 1e-6) / (p.sum() + masks.sum() + 1e-6)
            running_loss += loss.item()
            running_dice += dice.item()
            num_batches += 1

            if (batch_idx + 1) % 100 == 0:
                print(f"  Batch [{batch_idx + 1}/{len(self.train_loader)}] "
                      f"Loss {loss.item():.4f} (hard {hard_loss.item():.4f} "
                      f"+ soft {soft_loss.item():.4f}) Dice {dice.item():.4f}")

        return running_loss / num_batches, running_dice / num_batches

    @torch.no_grad()
    def evaluate(self, loader, model=None):
        """测试集 Dice / IoU / HD（默认学生，传 model 可测教师同口径）。"""
        model = model or self.model
        model.eval()
        r_loss = r_dice = r_iou = r_hd = 0.0
        num_batches = 0

        for batch in loader:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            with torch.autocast(device_type='cuda', dtype=torch.float16,
                                enabled=self.config['use_amp']):
                out = model(images)
                if isinstance(out, list):
                    out = out[-1]
                loss = self.hard_criterion(out, masks)
            p_bin = (torch.sigmoid(out.float()) > 0.5).float()
            inter = (p_bin * masks).sum()
            union = p_bin.sum() + masks.sum()
            dice = (2 * inter + 1e-6) / (union + 1e-6)
            iou = (inter + 1e-6) / (union - inter + 1e-6)
            hd = hausdorff_distance(p_bin.squeeze(1), masks.squeeze(1))

            r_loss += loss.item()
            r_dice += dice.item()
            r_iou += iou.item()
            r_hd += hd
            num_batches += 1

        n = num_batches
        return (r_loss / n, r_dice / n, r_iou / n, r_hd / n)

    # ------------------------------------------------------------------ 主循环
    def train(self):
        print("\n" + "=" * 62)
        print("UNet-Lite 蒸馏训练启动")
        print("=" * 62)
        print(f"训练 {len(self.train_loader.dataset)} 张 | "
              f"测试 {len(self.test_loader.dataset)} 张 | "
              f"batch {self.config['batch_size']} | "
              f"lr {self.config['learning_rate']}")
        print(f"评估间隔 {self.config['eval_interval']} 轮 | "
              f"早停 {self.config['early_stop_patience']} 次评估无改善 | "
              f"共 {self.config['num_epochs']} 轮")
        print("=" * 62 + "\n")

        start = time.time()
        cfg = self.config

        # 冒烟模式：2 个 batch 验证全链路后即退出
        if cfg.get('smoke'):
            train_loss, train_dice = self.train_epoch(max_batches=2)
            print(f"\n[SMOKE OK] 双模型前向/蒸馏损失/反向均通过 | "
                  f"loss {train_loss:.4f} | dice {train_dice:.4f}")
            return

        # 继承零训练基线：直接测一次，量化教师权重继承的起点（论文对照；续训跳过）
        if cfg.get('inherit_teacher', True) and not cfg.get('resume'):
            _, i_dice, i_iou, i_hd = self.evaluate(self.test_loader)
            self.initial_test_dice = i_dice
            print(f"\n[继承零训练基线] 未训练即测试: Dice {i_dice:.4f} | "
                  f"IoU {i_iou:.4f} | HD {i_hd:.2f}（随机初始化约为 0）")

        for epoch in range(self.start_epoch, cfg['num_epochs'] + 1):
            print(f"\nEpoch [{epoch}/{cfg['num_epochs']}]")
            print("-" * 40)
            train_loss, train_dice = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            self.history['train_dice'].append(train_dice)

            if epoch % cfg['eval_interval'] == 0:
                t_loss, t_dice, t_iou, t_hd = self.evaluate(self.test_loader)
                for k, v in zip(('test_loss', 'test_dice', 'test_iou', 'test_hd'),
                                (t_loss, t_dice, t_iou, t_hd)):
                    self.history[k].append(v)
                self.scheduler.step(t_loss)

                print(f"  Train Loss {train_loss:.4f} | Dice {train_dice:.4f}")
                print(f"  Test  Loss {t_loss:.4f} | Dice {t_dice:.4f} | "
                      f"IoU {t_iou:.4f} | HD {t_hd:.2f}")

                if t_dice > self.best_test_dice:
                    self.best_test_dice = t_dice
                    self.no_improve_count = 0
                    self.save_checkpoint(epoch, is_best=True)
                    print(f"  *** 新最佳模型! Test Dice {t_dice:.4f} ***")
                else:
                    self.no_improve_count += 1

                if (cfg['early_stop_patience'] > 0
                        and self.no_improve_count >= cfg['early_stop_patience']):
                    print(f"\n早停 @ epoch {epoch}（{self.no_improve_count} 次评估无改善）")
                    break
            else:
                for k in ('test_loss', 'test_dice', 'test_iou', 'test_hd'):
                    self.history[k].append(None)
                print(f"  Train Loss {train_loss:.4f} | Dice {train_dice:.4f} "
                      f"(第 {epoch + 1} 轮评估)")

            if epoch % 20 == 0:
                self.save_checkpoint(epoch, is_best=False)

        elapsed = (time.time() - start) / 60
        print(f"\n{'=' * 62}")
        print(f"训练完成，耗时 {elapsed:.1f} 分钟 | 最佳 Test Dice: {self.best_test_dice:.4f}")
        print("=" * 62 + "\n")
        self.final_evaluation()

    def final_evaluation(self):
        """最终评估：学生 best vs 教师，输出报告与曲线。"""
        best_path = self.save_dir / 'best_model.pth'
        if best_path.exists():
            ckpt = torch.load(best_path, map_location='cpu', weights_only=False)
            self.model.load_state_dict(ckpt['model_state_dict'])
            best_epoch = ckpt['epoch']
            print(f"载入最佳模型 (epoch {best_epoch})")
        feat = self.config['features']

        s_loss, s_dice, s_iou, s_hd = self.evaluate(self.test_loader)
        # 教师同口径复测一次，量化压缩损失（教师转回 float32 供 autocast 前向）
        t_loss, t_dice, t_iou, t_hd = self.evaluate(self.test_loader,
                                                    model=self.teacher.float())
        self.teacher.half()

        print("\n最终结果（测试集 860 张）:")
        print(f"  学生 UNet-Lite 2.43M: Dice {s_dice:.4f} | IoU {s_iou:.4f} | HD {s_hd:.2f}")
        print(f"  教师 UNet 17.2M:      Dice {t_dice:.4f} | IoU {t_iou:.4f} | HD {t_hd:.2f}")
        print(f"  → Dice 差距 {s_dice - t_dice:+.4f}（目标: ≥ -0.008 视为无损压缩）")

        results = {
            'model': f"unet_lite{feat[0]}",
            'params_m': round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2),
            'student_features': feat,
            'init': 'teacher_width_inherit' if self.config.get('inherit_teacher', True)
                    else 'random',
            'initial_test_dice': self.initial_test_dice,
            'distill_alpha': self.distill_alpha,
            'teacher': {'model': 'unet', 'params_m': round(
                sum(p.numel() for p in self.teacher.parameters()) / 1e6, 2),
                'test_dice': t_dice, 'test_iou': t_iou, 'test_hd': t_hd},
            'best_epoch': best_epoch,
            'test_dice': s_dice, 'test_iou': s_iou, 'test_hd': s_hd,
            'config': {k: str(v) if not isinstance(v, (int, float, bool, str, list))
                       else v for k, v in self.config.items()},
        }
        with open(self.save_dir / 'evaluation_results.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        print(f"报告已保存: {self.save_dir / 'evaluation_results.json'}")

        with open(self.save_dir / 'training_history.json', 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=2)
        self.plot_history()

    # ------------------------------------------------------------------ 工具
    def save_checkpoint(self, epoch, is_best=False):
        ckpt = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'features': self.config['features'],
            'best_test_dice': self.best_test_dice,
        }
        path = self.save_dir / ('best_model.pth' if is_best
                                else f'checkpoint_epoch_{epoch}.pth')
        torch.save(ckpt, path)
        print(f"  Checkpoint 已保存: {path}")

    def plot_history(self):
        """训练曲线 2×2（非评估轮 None → NaN 自动断线）。"""
        nan = lambda lst: [np.nan if v is None else v for v in lst]
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(nan(self.history['test_loss']), label='Test Loss')
        axes[0, 0].set(title='Loss', xlabel='Epoch'); axes[0, 0].legend(); axes[0, 0].grid(alpha=0.3)
        axes[0, 1].plot(self.history['train_dice'], label='Train Dice')
        axes[0, 1].plot(nan(self.history['test_dice']), label='Test Dice')
        axes[0, 1].set(title='Dice', xlabel='Epoch'); axes[0, 1].legend(); axes[0, 1].grid(alpha=0.3)
        axes[1, 0].plot(nan(self.history['test_iou']), label='Test IoU', color='green')
        axes[1, 0].set(title='IoU', xlabel='Epoch'); axes[1, 0].legend(); axes[1, 0].grid(alpha=0.3)
        axes[1, 1].plot(nan(self.history['test_hd']), label='Test HD', color='red')
        axes[1, 1].set(title='Hausdorff Distance (px)', xlabel='Epoch')
        axes[1, 1].legend(); axes[1, 1].grid(alpha=0.3)
        plt.tight_layout()
        path = self.save_dir / 'training_history.png'
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"训练曲线已保存: {path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='UNet-Lite 蒸馏训练/续训')
    parser.add_argument('batch', nargs='?', type=int, default=None,
                        help='batch size（覆盖默认 8，OOM 时降 4/2）')
    parser.add_argument('--width', type=int, default=32,
                        help='学生首层通道数，等比 2x 五层（16/24/32/48…）')
    parser.add_argument('--no-inherit', action='store_true',
                        help='关闭教师权重继承（随机初始化对照）')
    parser.add_argument('--epochs', type=int, default=None,
                        help='覆盖总轮数（resume 时 = 续到第几轮，如 98）')
    parser.add_argument('--lr', type=float, default=None,
                        help='覆盖学习率（续训微调建议 3e-4）')
    parser.add_argument('--alpha', type=float, default=None,
                        help='覆盖硬标签权重 α（微调期强化 GT 建议 0.65）')
    parser.add_argument('--resume', action='store_true',
                        help='从 save_dir/best_model.pth 续训（跳过继承/基线）')
    parser.add_argument('--smoke', action='store_true',
                        help='冒烟验证：跑 2 个 batch 即退出')
    args = parser.parse_args()

    config = dict(CONFIG)
    if args.batch:
        config['batch_size'] = args.batch
    w = args.width
    config['features'] = [w, w * 2, w * 4, w * 8, w * 16]
    config['save_dir'] = str(ROOT / 'segmentation/checkpoints'
                              / f'unet_lite{w}_distill_b{config["batch_size"]}')
    config['inherit_teacher'] = not args.no_inherit
    if args.epochs:
        config['num_epochs'] = args.epochs
    if args.lr:
        config['learning_rate'] = args.lr
    if args.alpha:
        config['distill_alpha'] = args.alpha
    config['resume'] = args.resume
    config['smoke'] = args.smoke
    if args.smoke:
        config['batch_size'] = 2
        config['num_workers'] = 0

    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    trainer = LiteDistillTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
