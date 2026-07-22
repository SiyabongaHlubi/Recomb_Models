import csv
import numpy as np
import os

def load_confusion_matrix(filepath):
    """
    Loads confusion matrix data.
    Returns:
        list of dict: Each dict has 'train', 'test', 'TP', 'TN', 'FP', 'FN'
    """
    data = []
    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        # Header is like: Model \ Test dataset,Test dataset,TP,TN,FP,FN
        for row in reader:
            if not row:
                continue
            train_sub = row[0].strip()
            test_sub = row[1].strip()
            tp = int(row[2])
            tn = int(row[3])
            fp = int(row[4])
            fn = int(row[5])
            data.append({
                'train': train_sub,
                'test': test_sub,
                'TP': tp,
                'TN': tn,
                'FP': fp,
                'FN': fn
            })
    return data

def analyze_cm_data(cm_data):
    """
    Computes diagnostic metrics for:
      - Diagonal entries (in-fold)
      - Off-diagonal entries (cross-subsample)
      - Overall entries (all 100)
    """
    # Group into diagonal, off-diagonal, overall
    diagonal_runs = []
    off_diagonal_runs = []
    overall_runs = []
    
    for run in cm_data:
        # Calculate individual run metrics
        tp, tn, fp, fn = run['TP'], run['TN'], run['FP'], run['FN']
        total = tp + tn + fp + fn
        accuracy = (tp + tn) / total if total > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        fpr = fp / (tn + fp) if (tn + fp) > 0 else 0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0
        
        run_stats = {
            **run,
            'accuracy': accuracy,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'precision': precision,
            'FPR': fpr,
            'FNR': fnr,
            'total': total
        }
        
        overall_runs.append(run_stats)
        if run['train'] == run['test']:
            diagonal_runs.append(run_stats)
        else:
            off_diagonal_runs.append(run_stats)
            
    def aggregate(runs):
        n = len(runs)
        if n == 0:
            return {}
        
        tps = [r['TP'] for r in runs]
        tns = [r['TN'] for r in runs]
        fps = [r['FP'] for r in runs]
        fns = [r['FN'] for r in runs]
        accs = [r['accuracy'] for r in runs]
        sens = [r['sensitivity'] for r in runs]
        specs = [r['specificity'] for r in runs]
        precs = [r['precision'] for r in runs]
        fprs = [r['FPR'] for r in runs]
        fnrs = [r['FNR'] for r in runs]
        
        return {
            'mean_TP': np.mean(tps),
            'mean_TN': np.mean(tns),
            'mean_FP': np.mean(fps),
            'mean_FN': np.mean(fns),
            'mean_accuracy': np.mean(accs),
            'std_accuracy': np.std(accs),
            'mean_sensitivity': np.mean(sens),
            'std_sensitivity': np.std(sens),
            'mean_specificity': np.mean(specs),
            'std_specificity': np.std(specs),
            'mean_precision': np.mean(precs),
            'std_precision': np.std(precs),
            'mean_FPR': np.mean(fprs),
            'mean_FNR': np.mean(fnrs)
        }
        
    return {
        'diagonal': aggregate(diagonal_runs),
        'off_diagonal': aggregate(off_diagonal_runs),
        'overall': aggregate(overall_runs)
    }

def main():
    base_dir = '/Users/Me/Desktop/cnns/final test'
    models = {
        'VGG-16': os.path.join(base_dir, 'Vgg-16/results/vgg16_cross_eval_confusion_matrix.csv'),
        'ResNet-50 Baseline': os.path.join(base_dir, 'resnet-50/results/resnet50_baseline_cross_eval_confusion_matrix.csv'),
        'ResNet-50 Optimized': os.path.join(base_dir, 'resnet-50/results/resnet50_optimized_cross_eval_confusion_matrix.csv')
    }
    
    results = {}
    for name, path in models.items():
        if os.path.exists(path):
            cm_data = load_confusion_matrix(path)
            results[name] = analyze_cm_data(cm_data)
        else:
            print(f"Warning: {path} not found")
            
    # Output the results in a readable format
    for name, metrics in results.items():
        print("="*60)
        print(f"MODEL: {name}")
        print("="*60)
        for key in ['diagonal', 'off_diagonal', 'overall']:
            print(f"\n--- {key.upper()} METRICS ---")
            m = metrics[key]
            print(f"  Accuracy:     {m['mean_accuracy']:.4f} ± {m['std_accuracy']:.4f}")
            print(f"  TP / TN / FP / FN (Mean): {m['mean_TP']:.1f} / {m['mean_TN']:.1f} / {m['mean_FP']:.1f} / {m['mean_FN']:.1f}")
            print(f"  Sensitivity (Recall):     {m['mean_sensitivity']:.4f} ± {m['std_sensitivity']:.4f}")
            print(f"  Specificity:              {m['mean_specificity']:.4f} ± {m['std_specificity']:.4f}")
            print(f"  Precision:                {m['mean_precision']:.4f} ± {m['std_precision']:.4f}")
            print(f"  False Positive Rate (FPR): {m['mean_FPR']:.4f}")
            print(f"  False Negative Rate (FNR): {m['mean_FNR']:.4f}")
        print("\n")

if __name__ == '__main__':
    main()
