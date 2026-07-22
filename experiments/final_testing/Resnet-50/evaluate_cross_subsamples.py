import argparse
import csv
import os

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(BASE_DIR, os.pardir))
DATA_DIR = os.path.join(WORKSPACE_ROOT, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'models')
BATCH_SIZE = 52

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def get_subsample_list():
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f'Dataset directory not found: {DATA_DIR}')
    subsamples = [name for name in os.listdir(DATA_DIR) if name.startswith('subsampling_')]
    return sorted(subsamples)


def build_model(device, model_type='resnet50', head_type='linear', trainable_depth=0, dropout_rate=0.0):
    if model_type == 'resnet50':
        model = models.resnet50(weights='DEFAULT')
        for param in model.parameters():
            param.requires_grad = False
        if trainable_depth > 0:
            layers_to_unfreeze = []
            if trainable_depth >= 4:
                layers_to_unfreeze.extend(model.layer4.parameters())
            if trainable_depth >= 3:
                layers_to_unfreeze.extend(model.layer3.parameters())
            if trainable_depth >= 2:
                layers_to_unfreeze.extend(model.layer2.parameters())
            if trainable_depth >= 1:
                layers_to_unfreeze.extend(model.layer1.parameters())
            for param in layers_to_unfreeze:
                param.requires_grad = True
        num_ftrs = model.fc.in_features
        if head_type == 'linear':
            model.fc = nn.Linear(num_ftrs, 2)
        else:
            model.fc = nn.Sequential(nn.Linear(num_ftrs, 512), nn.ReLU(inplace=True), nn.Dropout(dropout_rate), nn.Linear(512, 2))
    else:
        raise ValueError(f'Unsupported model type: {model_type}')
    return model.to(device)


def load_model_for_subsample(subsample, run_name, device, model_type='resnet50', head_type='linear', trainable_depth=0, dropout_rate=0.0):
    model_dir = os.path.join(CHECKPOINT_DIR, subsample, run_name)
    model_path = os.path.join(model_dir, 'best_model_final.pth')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Missing best model for {subsample}: {model_path}')
    model = build_model(device, model_type=model_type, head_type=head_type, trainable_depth=trainable_depth, dropout_rate=dropout_rate)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_test_loader(subsample):
    test_dir = os.path.join(DATA_DIR, subsample, 'TEST')
    dataset = ImageFolder(root=test_dir, transform=TRANSFORM)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False), len(dataset)


def evaluate_model(model, loader, device):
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


def main():
    parser = argparse.ArgumentParser(description='Cross-evaluate ResNet-50 models across all subsample test sets')
    parser.add_argument('--subsamples', nargs='+', help='Specific subsamples to include')
    parser.add_argument('--run-name', default='baseline', help='Run folder name inside models/<subsample>/')
    parser.add_argument('--output', default='results/resnet50_cross_eval.csv', help='Output CSV path')
    args = parser.parse_args()

    # Set model architecture parameters based on run name
    if args.run_name == 'baseline':
        head_type = 'linear'
        trainable_depth = 0
        dropout_rate = 0.0
    elif args.run_name == 'optimized':
        head_type = 'mlp'
        trainable_depth = 3
        dropout_rate = 0.2
    else:
        raise ValueError(f'Unknown run name: {args.run_name}. Use "baseline" or "optimized".')

    subsamples = args.subsamples or get_subsample_list()
    device = get_device()
    test_loaders = {}
    for subsample in subsamples:
        loader, total = load_test_loader(subsample)
        test_loaders[subsample] = loader
        print(f'Loaded {subsample}: {total} test samples')

    matrix = []
    confusion_matrices = []  # Store (tp, tn, fp, fn) for each evaluation
    for model_subsample in subsamples:
        model = load_model_for_subsample(model_subsample, args.run_name, device, 
                                          head_type=head_type, trainable_depth=trainable_depth, 
                                          dropout_rate=dropout_rate)
        row = []
        cm_row = []
        for test_subsample in subsamples:
            accuracy, tp, tn, fp, fn = evaluate_model(model, test_loaders[test_subsample], device)
            row.append(accuracy)
            cm_row.append((tp, tn, fp, fn))
        matrix.append(row)
        confusion_matrices.append(cm_row)

    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['Model \\ Test dataset'] + subsamples)
        for model_name, row in zip(subsamples, matrix):
            writer.writerow([model_name] + [f'{value:.4f}' for value in row])
    print(f'Saved cross-evaluation table to {output_path}')
    
    # Save confusion matrix metrics
    cm_output_path = output_path.replace('.csv', '_confusion_matrix.csv')
    with open(cm_output_path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['Model \\ Test dataset', 'Test dataset', 'TP', 'TN', 'FP', 'FN'])
        for model_name, cm_row in zip(subsamples, confusion_matrices):
            for test_name, (tp, tn, fp, fn) in zip(subsamples, cm_row):
                writer.writerow([model_name, test_name, tp, tn, fp, fn])
    print(f'Saved confusion matrix metrics to {cm_output_path}')


if __name__ == '__main__':
    main()
