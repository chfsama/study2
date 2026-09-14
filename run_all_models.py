"""
批量训练多个分类模型（串行，独立进程）
依次运行: ResNet18 → EfficientNet-B1 → Swin-T
每个模型训练完成后自动继续下一个，单个失败不影响后续。

用法:
    python run_all_models.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

# 每个模型: [args...]
# 注意: Swin-T 显存占用较大，batch-size 调小
MODELS = [
    ['--model', 'resnet18'],
    ['--model', 'efficientnet_bx', '--variant', 'b1'],
    ['--model', 'swin', '--variant', 'swin_t', '--batch-size', '4'],
]


def main():
    results = {}
    for i, args in enumerate(MODELS, 1):
        name = args[1]
        print(f"\n{'='*70}")
        print(f"[{i}/{len(MODELS)}] 开始训练: {' '.join(args)}")
        print(f"{'='*70}")

        cmd = [PYTHON, str(ROOT / 'run_cls_training.py')] + args
        ret = subprocess.run(cmd, cwd=str(ROOT))
        results[name] = ret.returncode == 0

        if results[name]:
            print(f"\n✓ {name} 训练完成")
        else:
            print(f"\n!!! {name} 训练失败 (exit code {ret.returncode})，继续下一个")

    print(f"\n{'='*70}")
    print("全部训练任务结束:")
    for name, ok in results.items():
        print(f"  {'✓' if ok else '✗'} {name}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
