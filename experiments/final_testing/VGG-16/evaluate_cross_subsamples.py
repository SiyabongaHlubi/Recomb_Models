"""
Cross-evaluate saved VGG16 models across all subsample test datasets.

This script loads the best saved model for each subsample from
`model_checkpoints/<subsample>/best_model_final.pth` and evaluates it on every
subsample's `TEST` set under `data`.

The dataset structure must match:
    data/subsampling_<N>/TEST/<class>/*

This script does not train models. It expects a saved `best_model_final.pth`
for each subsample.

The output is a matrix where:
- rows = model trained on a subsample
- columns = dataset tested on a subsample

Examples:
    python3 evaluate_cross_subsamples.py
    python3 evaluate_cross_subsamples.py --output cross_evaluation_results.xlsx
    python3 evaluate_cross_subsamples.py --subsamples subsampling_01 subsampling_02
"""

import argparse
import csv
import os

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

try:
    import pandas as pd
except ImportError:
    pd = None

# Root paths for dataset folders and model checkpoints.
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(BASE_DIR, os.pardir))
DATA_DIR = os.path.join(WORKSPACE_ROOT, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'model_checkpoints')

# Batch size used for evaluating the test sets.
BATCH_SIZE = 52

# Standard ImageNet preprocessing used by the VGG-16 model.
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def get_device():
    """Choose the best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def get_subsample_list():
    """Return a sorted list of available subsample directories under DATA_DIR."""
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    subsamples = [name for name in os.listdir(DATA_DIR) if name.startswith('subsampling_')]
    return sorted(subsamples)


def build_model(device):
    """Create a pretrained VGG-16 model and replace the final classifier for 2 classes."""
    model = models.vgg16(weights='DEFAULT')

    # Freeze feature extractor parameters so only the final classifier is used.
    for param in model.features.parameters():
        param.requires_grad = False

    num_ftrs = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(num_ftrs, 2)
    return model.to(device)


def load_model_for_subsample(subsample, device):
    """Load the trained checkpoint for a specific subsample model."""
    model_dir = os.path.join(CHECKPOINT_DIR, subsample)
    model_path = os.path.join(model_dir, 'best_model_final.pth')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing best model for {subsample}: {model_path}")

    model = build_model(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_test_loader(subsample):
    """Create a DataLoader for the test set of one subsample."""
    test_dir = os.path.join(DATA_DIR, subsample, 'TEST')
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Missing TEST dataset for {subsample}: {test_dir}")

    dataset = ImageFolder(root=test_dir, transform=TRANSFORM)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    return loader, len(dataset)


def evaluate_model(model, loader, device):
    """Compute accuracy and confusion matrix metrics of a model on a single DataLoader."""
    total = 0
    correct = 0
    tp = 0
    tn = 0
    fp = 0
    fn = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels).item()
            total += labels.size(0)
            
            # Compute confusion matrix metrics
            for pred, label in zip(preds, labels):
                if pred == 1 and label == 1:
                    tp += 1
                elif pred == 0 and label == 0:
                    tn += 1
                elif pred == 1 and label == 0:
                    fp += 1
                elif pred == 0 and label == 1:
                    fn += 1

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, tp, tn, fp, fn


def write_csv(output_path, subsamples, matrix):
    """Save the cross-evaluation accuracy table as a CSV file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, mode='w', newline='') as csv_file:
        writer = csv.writer(csv_file)

        # First row is a header with the test dataset names.
        header = ['Model \ Test dataset'] + subsamples
        writer.writerow(header)

        # Each subsequent row is one model evaluated on all test sets.
        for model_name, row in zip(subsamples, matrix):
            formatted_row = [f'{value:.4f}' if value is not None else '' for value in row]
            writer.writerow([model_name] + formatted_row)


def write_confusion_matrix_csv(output_path, subsamples, confusion_matrices):
    """Save the confusion matrix metrics as a CSV file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, mode='w', newline='') as csv_file:
        writer = csv.writer(csv_file)

        # Header row
        header = ['Model \\ Test dataset', 'Test dataset', 'TP', 'TN', 'FP', 'FN']
        writer.writerow(header)

        # Each row is one model evaluated on one test set
        for model_name, cm_row in zip(subsamples, confusion_matrices):
            for test_name, (tp, tn, fp, fn) in zip(subsamples, cm_row):
                writer.writerow([model_name, test_name, tp, tn, fp, fn])


def write_excel(output_path, subsamples, matrix):
    """Save the cross-evaluation accuracy table as an Excel .xlsx file."""
    if pd is None:
        raise RuntimeError('pandas is required to write .xlsx files. Install it with `pip install pandas openpyxl`.')

    data = {
        'Model \ Test dataset': subsamples,
    }

    for col_name, column_values in zip(subsamples, zip(*matrix)):
        data[col_name] = [f'{value:.4f}' if value is not None else '' for value in column_values]

    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_excel(output_path, index=False)


def main():
    """Main script logic: parse args, load data/models, evaluate, and write results."""
    parser = argparse.ArgumentParser(
        description='Cross-evaluate each subsample model on all subsample test sets'
    )
    parser.add_argument('--subsamples', nargs='+', help='Specific subsamples to include (default: all)')
    parser.add_argument('--output', default='results/cross_evaluation_results.csv', help='CSV or XLSX output filename')
    args = parser.parse_args()

    # Determine which subsamples to process.
    subsamples = args.subsamples or get_subsample_list()
    available_subsamples = get_subsample_list()
    missing = [sub for sub in subsamples if sub not in available_subsamples]
    if missing:
        print(f'Skipping unknown subsamples: {missing}')
        subsamples = [sub for sub in subsamples if sub in available_subsamples]

    if not subsamples:
        raise ValueError('No valid subsamples were found.')

    device = get_device()
    print('Device:', device)

    # Load all requested test datasets before evaluating any models.
    print('Loading test datasets...')
    test_loaders = {}
    sample_counts = {}
    for subsample in subsamples:
        loader, total = load_test_loader(subsample)
        test_loaders[subsample] = loader
        sample_counts[subsample] = total
        print(f'  {subsample}: {total} test samples')

    # Cross-evaluate each subsample model on every subsample test set.
    matrix = []
    confusion_matrices = []  # Store (tp, tn, fp, fn) for each evaluation
    for model_subsample in subsamples:
        print(f'Loading model for {model_subsample}...')
        model = load_model_for_subsample(model_subsample, device)

        row = []
        cm_row = []
        for test_subsample in subsamples:
            print(f'  Evaluating {model_subsample} on {test_subsample} test data...')
            accuracy, tp, tn, fp, fn = evaluate_model(model, test_loaders[test_subsample], device)
            row.append(accuracy)
            cm_row.append((tp, tn, fp, fn))
        matrix.append(row)
        confusion_matrices.append(cm_row)

    output_path = os.path.abspath(args.output)
    if output_path.lower().endswith('.xlsx'):
        write_excel(output_path, subsamples, matrix)
        print(f'Saved cross-evaluation table to {output_path} (native Excel format)')
    else:
        write_csv(output_path, subsamples, matrix)
        print(f'Saved cross-evaluation table to {output_path}')
        print('This file is Excel-compatible and can be opened directly in Excel.')

    # Save confusion matrix metrics
    cm_output_path = output_path.replace('.csv', '_confusion_matrix.csv')
    write_confusion_matrix_csv(cm_output_path, subsamples, confusion_matrices)
    print(f'Saved confusion matrix metrics to {cm_output_path}')

    print('Matrix rows = model trained on, columns = test dataset')


if __name__ == '__main__':
    main()
