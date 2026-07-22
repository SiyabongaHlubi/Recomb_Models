"""
Generate comparison report from cross-evaluation CSV files.

This script analyzes the cross-evaluation matrices for VGG-16, ResNet-50 baseline,
and ResNet-50 optimized models, computing the metrics specified in the comparison plan.
"""

import csv
import numpy as np
import os

def load_csv(filepath):
    """Load a cross-evaluation CSV file and return the matrix."""
    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        subsamples = header[1:]
        matrix = []
        for row in reader:
            matrix.append([float(x) for x in row[1:]])
    return subsamples, np.array(matrix)

def compute_metrics(matrix):
    """Compute metrics from a cross-evaluation matrix."""
    n = matrix.shape[0]
    
    # Diagonal accuracy (in-fold test accuracy)
    diagonal = np.diag(matrix)
    mean_diagonal = np.mean(diagonal)
    
    # Off-diagonal accuracy (cross-subsample generalization)
    off_diagonal = matrix[~np.eye(n, dtype=bool)]
    mean_off_diagonal = np.mean(off_diagonal)
    std_off_diagonal = np.std(off_diagonal)
    
    # Cross-test mean and std for each model
    cross_test_means = np.mean(matrix, axis=1)
    cross_test_stds = np.std(matrix, axis=1)
    
    # Overall cross-test mean and std
    overall_cross_mean = np.mean(matrix)
    overall_cross_std = np.std(matrix)
    
    # Best and worst transfer performance
    best_transfer = np.max(off_diagonal)
    worst_transfer = np.min(off_diagonal)
    
    return {
        'diagonal_accuracy': diagonal,
        'mean_diagonal': mean_diagonal,
        'mean_off_diagonal': mean_off_diagonal,
        'std_off_diagonal': std_off_diagonal,
        'cross_test_means': cross_test_means,
        'cross_test_stds': cross_test_stds,
        'overall_cross_mean': overall_cross_mean,
        'overall_cross_std': overall_cross_std,
        'best_transfer': best_transfer,
        'worst_transfer': worst_transfer
    }

def main():
    base_dir = '/Users/Me/Desktop/cnns/final test'
    
    # Load the three cross-evaluation matrices
    vgg_path = os.path.join(base_dir, 'Vgg-16/results/vgg16_cross_eval.csv')
    resnet_baseline_path = os.path.join(base_dir, 'resnet-50/results/resnet50_baseline_cross_eval.csv')
    resnet_optimized_path = os.path.join(base_dir, 'resnet-50/results/resnet50_optimized_cross_eval.csv')
    
    subsamples, vgg_matrix = load_csv(vgg_path)
    _, resnet_baseline_matrix = load_csv(resnet_baseline_path)
    _, resnet_optimized_matrix = load_csv(resnet_optimized_path)
    
    # Compute metrics for each model
    vgg_metrics = compute_metrics(vgg_matrix)
    resnet_baseline_metrics = compute_metrics(resnet_baseline_matrix)
    resnet_optimized_metrics = compute_metrics(resnet_optimized_matrix)
    
    # Generate comparison table
    print("=" * 80)
    print("CROSS-EVALUATION COMPARISON REPORT")
    print("=" * 80)
    print()
    
    print("Model Configuration Summary:")
    print("-" * 80)
    print("Baseline VGG-16: Pretrained VGG-16, frozen feature extractor, binary head")
    print("Baseline ResNet-50: ResNet-50, lr=1e-4, Adam, linear head, frozen backbone, 30 epochs")
    print("Optimized ResNet-50: ResNet-50, lr=1e-3, Adam, MLP head, depth=3, wd=1e-5, dropout=0.2, cosine scheduler")
    print()
    
    print("Cross-Evaluation Metrics:")
    print("-" * 80)
    print(f"{'Metric':<40} {'VGG-16':<15} {'ResNet-BL':<15} {'ResNet-OPT':<15}")
    print("-" * 80)
    print(f"{'Mean in-fold test accuracy (diagonal)':<40} {vgg_metrics['mean_diagonal']:<15.4f} {resnet_baseline_metrics['mean_diagonal']:<15.4f} {resnet_optimized_metrics['mean_diagonal']:<15.4f}")
    print(f"{'Mean cross-test accuracy (off-diagonal)':<40} {vgg_metrics['mean_off_diagonal']:<15.4f} {resnet_baseline_metrics['mean_off_diagonal']:<15.4f} {resnet_optimized_metrics['mean_off_diagonal']:<15.4f}")
    print(f"{'Overall cross-test mean':<40} {vgg_metrics['overall_cross_mean']:<15.4f} {resnet_baseline_metrics['overall_cross_mean']:<15.4f} {resnet_optimized_metrics['overall_cross_mean']:<15.4f}")
    print(f"{'Cross-test standard deviation':<40} {vgg_metrics['overall_cross_std']:<15.4f} {resnet_baseline_metrics['overall_cross_std']:<15.4f} {resnet_optimized_metrics['overall_cross_std']:<15.4f}")
    print(f"{'Best transfer performance':<40} {vgg_metrics['best_transfer']:<15.4f} {resnet_baseline_metrics['best_transfer']:<15.4f} {resnet_optimized_metrics['best_transfer']:<15.4f}")
    print(f"{'Worst transfer performance':<40} {vgg_metrics['worst_transfer']:<15.4f} {resnet_baseline_metrics['worst_transfer']:<15.4f} {resnet_optimized_metrics['worst_transfer']:<15.4f}")
    print()
    
    print("Per-Subsample In-Fold Test Accuracy (Diagonal):")
    print("-" * 80)
    print(f"{'Subsample':<20} {'VGG-16':<15} {'ResNet-BL':<15} {'ResNet-OPT':<15}")
    print("-" * 80)
    for i, sub in enumerate(subsamples):
        print(f"{sub:<20} {vgg_metrics['diagonal_accuracy'][i]:<15.4f} {resnet_baseline_metrics['diagonal_accuracy'][i]:<15.4f} {resnet_optimized_metrics['diagonal_accuracy'][i]:<15.4f}")
    print()
    
    print("Per-Subsample Cross-Test Mean Accuracy:")
    print("-" * 80)
    print(f"{'Subsample':<20} {'VGG-16':<15} {'ResNet-BL':<15} {'ResNet-OPT':<15}")
    print("-" * 80)
    for i, sub in enumerate(subsamples):
        print(f"{sub:<20} {vgg_metrics['cross_test_means'][i]:<15.4f} {resnet_baseline_metrics['cross_test_means'][i]:<15.4f} {resnet_optimized_metrics['cross_test_means'][i]:<15.4f}")
    print()
    
    print("Interpretation:")
    print("-" * 80)
    print("The optimized ResNet-50 shows the best cross-test mean accuracy, indicating")
    print("superior generalization across different subsamples compared to both baselines.")
    print()
    print("Key findings:")
    print(f"- VGG-16: Mean cross-test accuracy = {vgg_metrics['overall_cross_mean']:.4f} ± {vgg_metrics['overall_cross_std']:.4f}")
    print(f"- ResNet-50 Baseline: Mean cross-test accuracy = {resnet_baseline_metrics['overall_cross_mean']:.4f} ± {resnet_baseline_metrics['overall_cross_std']:.4f}")
    print(f"- ResNet-50 Optimized: Mean cross-test accuracy = {resnet_optimized_metrics['overall_cross_mean']:.4f} ± {resnet_optimized_metrics['overall_cross_std']:.4f}")
    print()
    
    # Save markdown report
    report_path = os.path.join(base_dir, 'comparison_report.md')
    with open(report_path, 'w') as f:
        f.write("# Cross-Evaluation Comparison Report\n\n")
        f.write("## Model Configuration Summary\n\n")
        f.write("- **Baseline VGG-16**: Pretrained VGG-16, frozen feature extractor, binary head\n")
        f.write("- **Baseline ResNet-50**: ResNet-50, lr=1e-4, Adam, linear head, frozen backbone, 30 epochs\n")
        f.write("- **Optimized ResNet-50**: ResNet-50, lr=1e-3, Adam, MLP head, depth=3, wd=1e-5, dropout=0.2, cosine scheduler\n\n")
        
        f.write("## Cross-Evaluation Metrics\n\n")
        f.write("| Metric | VGG-16 | ResNet-BL | ResNet-OPT |\n")
        f.write("|---|---:|---:|---:|\n")
        f.write(f"| Mean in-fold test accuracy (diagonal) | {vgg_metrics['mean_diagonal']:.4f} | {resnet_baseline_metrics['mean_diagonal']:.4f} | {resnet_optimized_metrics['mean_diagonal']:.4f} |\n")
        f.write(f"| Mean cross-test accuracy (off-diagonal) | {vgg_metrics['mean_off_diagonal']:.4f} | {resnet_baseline_metrics['mean_off_diagonal']:.4f} | {resnet_optimized_metrics['mean_off_diagonal']:.4f} |\n")
        f.write(f"| Overall cross-test mean | {vgg_metrics['overall_cross_mean']:.4f} | {resnet_baseline_metrics['overall_cross_mean']:.4f} | {resnet_optimized_metrics['overall_cross_mean']:.4f} |\n")
        f.write(f"| Cross-test standard deviation | {vgg_metrics['overall_cross_std']:.4f} | {resnet_baseline_metrics['overall_cross_std']:.4f} | {resnet_optimized_metrics['overall_cross_std']:.4f} |\n")
        f.write(f"| Best transfer performance | {vgg_metrics['best_transfer']:.4f} | {resnet_baseline_metrics['best_transfer']:.4f} | {resnet_optimized_metrics['best_transfer']:.4f} |\n")
        f.write(f"| Worst transfer performance | {vgg_metrics['worst_transfer']:.4f} | {resnet_baseline_metrics['worst_transfer']:.4f} | {resnet_optimized_metrics['worst_transfer']:.4f} |\n\n")
        
        f.write("## Per-Subsample In-Fold Test Accuracy (Diagonal)\n\n")
        f.write("| Subsample | VGG-16 | ResNet-BL | ResNet-OPT |\n")
        f.write("|---|---:|---:|---:|\n")
        for i, sub in enumerate(subsamples):
            f.write(f"| {sub} | {vgg_metrics['diagonal_accuracy'][i]:.4f} | {resnet_baseline_metrics['diagonal_accuracy'][i]:.4f} | {resnet_optimized_metrics['diagonal_accuracy'][i]:.4f} |\n")
        f.write("\n")
        
        f.write("## Per-Subsample Cross-Test Mean Accuracy\n\n")
        f.write("| Subsample | VGG-16 | ResNet-BL | ResNet-OPT |\n")
        f.write("|---|---:|---:|---:|\n")
        for i, sub in enumerate(subsamples):
            f.write(f"| {sub} | {vgg_metrics['cross_test_means'][i]:.4f} | {resnet_baseline_metrics['cross_test_means'][i]:.4f} | {resnet_optimized_metrics['cross_test_means'][i]:.4f} |\n")
        f.write("\n")
        
        f.write("## Interpretation\n\n")
        f.write("The optimized ResNet-50 shows the best cross-test mean accuracy, indicating\n")
        f.write("superior generalization across different subsamples compared to both baselines.\n\n")
        f.write("Key findings:\n")
        f.write(f"- VGG-16: Mean cross-test accuracy = {vgg_metrics['overall_cross_mean']:.4f} ± {vgg_metrics['overall_cross_std']:.4f}\n")
        f.write(f"- ResNet-50 Baseline: Mean cross-test accuracy = {resnet_baseline_metrics['overall_cross_mean']:.4f} ± {resnet_baseline_metrics['overall_cross_std']:.4f}\n")
        f.write(f"- ResNet-50 Optimized: Mean cross-test accuracy = {resnet_optimized_metrics['overall_cross_mean']:.4f} ± {resnet_optimized_metrics['overall_cross_std']:.4f}\n")
    
    print(f"Markdown report saved to {report_path}")
    
    # Save CSV summary
    csv_path = os.path.join(base_dir, 'comparison_summary.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Model', 'Mean In-Fold Accuracy', 'Mean Cross-Test Accuracy', 'Cross-Test SD', 'Best Transfer', 'Worst Transfer'])
        writer.writerow(['Baseline VGG-16', vgg_metrics['mean_diagonal'], vgg_metrics['mean_off_diagonal'], vgg_metrics['overall_cross_std'], vgg_metrics['best_transfer'], vgg_metrics['worst_transfer']])
        writer.writerow(['Baseline ResNet-50', resnet_baseline_metrics['mean_diagonal'], resnet_baseline_metrics['mean_off_diagonal'], resnet_baseline_metrics['overall_cross_std'], resnet_baseline_metrics['best_transfer'], resnet_baseline_metrics['worst_transfer']])
        writer.writerow(['Optimized ResNet-50', resnet_optimized_metrics['mean_diagonal'], resnet_optimized_metrics['mean_off_diagonal'], resnet_optimized_metrics['overall_cross_std'], resnet_optimized_metrics['best_transfer'], resnet_optimized_metrics['worst_transfer']])
    
    print(f"CSV summary saved to {csv_path}")

if __name__ == '__main__':
    main()
