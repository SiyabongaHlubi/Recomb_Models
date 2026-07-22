import argparse
import os
import subprocess
import sys

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(BASE_DIR, os.pardir))


def run_command(cmd, description):
    print(f"\n=== {description} ===")
    print(' '.join(cmd))
    result = subprocess.run(cmd, cwd=WORKSPACE_ROOT, text=True)
    if result.returncode != 0:
        raise SystemExit(f"Command failed: {' '.join(cmd)}")


def main():
    parser = argparse.ArgumentParser(description='Run baseline ResNet-50, optimized ResNet-50, and VGG-16 experiments in order')
    parser.add_argument('--subsamples', nargs='+', default=None, help='Optional list of subsamples to run')
    parser.add_argument('--skip-resnet-baseline', action='store_true')
    parser.add_argument('--skip-resnet-optimized', action='store_true')
    parser.add_argument('--skip-vgg', action='store_true')
    args = parser.parse_args()

    subsamples = args.subsamples
    if subsamples is None:
        subsamples = [f'subsampling_{i:02d}' for i in range(1, 11)]

    if not args.skip_resnet_baseline:
        run_command([
            sys.executable,
            'resnet-50/train_subsamples.py',
            '--subsamples', *subsamples,
            '--num-epochs', '30',
            '--run-name', 'baseline',
            '--learning-rate', '1e-4',
            '--optimizer-name', 'adam',
            '--head-type', 'linear',
            '--trainable-depth', '0',
            '--weight-decay', '0.0',
            '--dropout-rate', '0.0',
            '--scheduler-type', 'constant',
        ], 'Running ResNet-50 baseline')

    if not args.skip_resnet_optimized:
        run_command([
            sys.executable,
            'resnet-50/train_subsamples.py',
            '--subsamples', *subsamples,
            '--num-epochs', '30',
            '--run-name', 'optimized',
            '--learning-rate', '1e-3',
            '--optimizer-name', 'adam',
            '--head-type', 'mlp',
            '--trainable-depth', '3',
            '--weight-decay', '1e-5',
            '--dropout-rate', '0.2',
            '--scheduler-type', 'cosine',
        ], 'Running optimized ResNet-50')

    if not args.skip_vgg:
        run_command([
            sys.executable,
            'Vgg-16/train_subsamples.py',
            '--subsamples', *subsamples,
            '--all',
        ], 'Running VGG-16 baseline')

    print('\nAll requested runs completed.')


if __name__ == '__main__':
    main()
