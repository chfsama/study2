"""
知识蒸馏训练脚本：用已训练好的大模型（教师）指导轻量化学生模型训练。

核心思想 (Hinton et al., 2015, Distilling the Knowledge in a Neural Network):
    学生模型除了学习真实标签（hard label），还模仿教师的软输出（soft logits），
    从而学到教师对类别相似度的理解，小模型也能达到接近大模型的精度。

损失函数:
    L = alpha * CE(student, y) + (1 - alpha) * T^2 * KL(softmax(student/T) || softmax(teacher/T))

用法:
    python classification/distill_train.py
    或
    python -c "from classification.distill_train import main; main()"

可配置项:
    teacher_checkpoint: 教师模型 checkpoint 路径
    temperature:        蒸馏温度 T（越大软标签分布越平滑）
    distill_alpha:      硬标签损失权重（1-alpha 为蒸馏损失权重）
"""
import argparse
import sys
from pathlib import Path
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

# 将项目根目录加入 sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from classification.train import BrainTumorTrainer, get_default_config
from classification.model import create_model


class DistillTrainer(BrainTumorTrainer):
    """知识蒸馏训练器：教师模型指导轻量学生模型。

    支持单教师或多教师（教师集成）蒸馏：
    - 单教师: config['teacher_checkpoint'] + config['teacher_model']
    - 多教师: config['teacher_ensemble'] = [
          {'model': 'efficientnet_b0', 'checkpoint': '...'},
          {'model': 'resnet18', 'checkpoint': '...'},
          {'model': 'efficientnet_bx', 'variant': 'b1', 'checkpoint': '...'},
      ]
      前向时取多个教师 logits 的均值作为软标签（teacher ensemble distillation）。
    """

    def __init__(self, config):
        # 先构建学生模型（父类 __init__ 完成数据加载、模型、优化器、调度器）
        super().__init__(config)

        # 加载教师模型（冻结，不参与训练）
        ensemble = config.get('teacher_ensemble')
        if ensemble:
            teacher_specs = ensemble
        else:
            teacher_specs = [{
                'model': config.get('teacher_model', 'efficientnet_b0'),
                'variant': config.get('teacher_variant'),
                'checkpoint': config['teacher_checkpoint'],
            }]

        self.teachers = nn.ModuleList()
        for spec in teacher_specs:
            kwargs = {}
            if spec.get('variant'):
                kwargs['variant'] = spec['variant']
            teacher = create_model(
                model_name=spec['model'],
                num_classes=len(self.class_names),
                pretrained=False,
                **kwargs
            ).to(self.device)
            ckpt = torch.load(spec['checkpoint'], map_location=self.device)
            teacher.load_state_dict(ckpt['model_state_dict'])
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            self.teachers.append(teacher)

            t_params = sum(p.numel() for p in teacher.parameters())
            print(f"教师模型: {spec['model']} ({t_params/1e6:.2f}M 参数) "
                  f"<- {spec['checkpoint']}")

        # 蒸馏超参数
        self.temperature = config.get('temperature', 4.0)
        self.distill_alpha = config.get('distill_alpha', 0.5)
        # 困难样本加权蒸馏：按教师置信度加权软标签损失（0=关闭）
        self.conf_weight = config.get('conf_weight', 0.0)

        # 参数统计
        student_params = sum(p.numel() for p in self.model.parameters())
        print(f"学生模型: {config['model_name']} ({student_params/1e6:.2f}M 参数)")
        print(f"蒸馏配置: T={self.temperature}  alpha={self.distill_alpha}  "
              f"教师数量={len(self.teachers)}  conf_weight={self.conf_weight}")

    @torch.no_grad()
    def teacher_forward(self, images):
        """所有教师前向，返回平均 logits（教师集成）。"""
        logits = None
        for teacher in self.teachers:
            t_out = teacher(images)
            logits = t_out if logits is None else logits + t_out
        return logits / len(self.teachers)

    def distill_loss(self, student_logits, teacher_logits, labels):
        """蒸馏损失 = 硬标签 CE + 软标签 KL（可选按教师置信度加权）。

        困难样本加权（conf_weight > 0）:
            教师对某样本越确信（softmax 最大概率越高），说明该样本的
            知识越可靠，蒸馏损失权重越大；教师也犹豫的样本（常为数据
            本身难分/标注存疑）权重低，避免学生被不可靠软标签误导。
        """
        hard_loss = self.criterion(student_logits, labels)

        # 软标签 KL 散度（乘以 T^2 保持梯度量级，Hinton 论文标准做法）
        log_soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)

        if self.conf_weight > 0:
            # 逐样本 KL，再按教师置信度加权平均
            kl_per_sample = F.kl_div(
                log_soft_student, soft_teacher, reduction='none'
            ).sum(dim=1)
            teacher_conf = soft_teacher.max(dim=1).values
            weights = (self.conf_weight * teacher_conf
                       + (1 - self.conf_weight))
            soft_loss = (kl_per_sample * weights).mean() * (self.temperature ** 2)
        else:
            soft_loss = F.kl_div(
                log_soft_student, soft_teacher,
                reduction='batchmean'
            ) * (self.temperature ** 2)

        return (self.distill_alpha * hard_loss
                + (1 - self.distill_alpha) * soft_loss)

    def train_epoch(self):
        """训练一个 epoch：学生前向 + 教师前向 + 蒸馏损失。"""
        self.model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        autocast_ctx = (
            torch.amp.autocast('cuda', enabled=True)
            if self.use_amp else nullcontext()
        )

        for batch_idx, batch in enumerate(self.train_loader):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)

            self.optimizer.zero_grad()
            with autocast_ctx:
                student_outputs = self.model(images)
                teacher_outputs = self.teacher_forward(images)
                loss = self.distill_loss(student_outputs, teacher_outputs, labels)

            # AMP 反向传播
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
            _, predicted = torch.max(student_outputs, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += images.size(0)

            if (batch_idx + 1) % 50 == 0:
                print(f"  Batch [{batch_idx + 1}/{len(self.train_loader)}] "
                      f"Loss: {loss.item():.4f}")

        epoch_loss = running_loss / total_samples
        epoch_acc = correct_predictions / total_samples
        return epoch_loss, epoch_acc


def main():
    parser = argparse.ArgumentParser(description='知识蒸馏训练')
    parser.add_argument('--model', default='efficientnet_lite',
                        help='学生模型: efficientnet_lite / efficientnet_cbam / efficientnet_deepsa')
    parser.add_argument('--width-mult', type=float, default=0.75, help='宽度缩放')
    parser.add_argument('--depth-mult', type=float, default=0.75, help='深度缩放')
    parser.add_argument('--epochs', type=int, default=70, help='训练轮数')
    parser.add_argument('--lr', type=float, default=3e-4, help='学习率')
    parser.add_argument('--save-dir', default=None, help='保存目录')
    parser.add_argument('--temperature', type=float, default=6.0,
                        help='蒸馏温度 T（越大软标签越平滑）')
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='硬标签损失权重（1-alpha 为蒸馏损失权重）')
    parser.add_argument('--conf-weight', type=float, default=0.0,
                        help='困难样本加权: 按教师置信度加权蒸馏损失 (0=关闭, 1=完全按置信度)')
    parser.add_argument('--aug-level', default='medical',
                        choices=['medical', 'standard', 'strong'],
                        help='数据增强: medical(医学专用,默认) / standard / strong')
    parser.add_argument('--single-teacher', action='store_true',
                        help='只用 B0 tuned 单教师（默认三教师集成）')
    args = parser.parse_args()

    config = get_default_config()
    config['model_name'] = args.model
    config['width_mult'] = args.width_mult
    config['depth_mult'] = args.depth_mult
    config['save_dir'] = (args.save_dir or
        f'./classification/checkpoints/{args.model}_w{args.width_mult}_d{args.depth_mult}_distill'
        f'_T{args.temperature}_a{args.alpha}_cw{args.conf_weight}')
    config['aug_level'] = args.aug_level    # 医学专用增强（MRI 灰度图，去掉无意义饱和度扰动）
    config['num_epochs'] = args.epochs      # 蒸馏训练更长，充分吸收教师知识
    config['learning_rate'] = args.lr       # 从头训练的小模型用小学习率更稳
    config['early_stop_patience'] = 15      # 蒸馏收敛慢，放宽早停

    # 蒸馏专属配置
    config['temperature'] = args.temperature
    config['distill_alpha'] = args.alpha
    config['conf_weight'] = args.conf_weight   # 困难样本加权蒸馏

    if args.single_teacher:
        config['teacher_checkpoint'] = './classification/checkpoints/efficientnet_b0_tuned/best_model.pth'
        config['teacher_model'] = 'efficientnet_b0'
        teacher_desc = 'efficientnet_b0_tuned (单教师)'
    else:
        # 教师集成：B0 tuned + ResNet18 + EfficientNet-B1（三模型平均 logits）
        config['teacher_ensemble'] = [
            {'model': 'efficientnet_b0',
             'checkpoint': './classification/checkpoints/efficientnet_b0_tuned/best_model.pth'},
            {'model': 'resnet18',
             'checkpoint': './classification/checkpoints/resnet18/best_model.pth'},
            {'model': 'efficientnet_bx', 'variant': 'b1',
             'checkpoint': './classification/checkpoints/b1/best_model.pth'},
        ]
        teacher_desc = '三教师集成 (B0+ResNet18+B1)'

    print(f"\n>>> 知识蒸馏训练: 教师={teacher_desc} 学生={args.model}(w{args.width_mult},d{args.depth_mult})")
    print(f">>> T={config['temperature']} alpha={config['distill_alpha']} conf_weight={config['conf_weight']} "
          f"epochs={config['num_epochs']} lr={config['learning_rate']} aug={args.aug_level}")

    trainer = DistillTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
