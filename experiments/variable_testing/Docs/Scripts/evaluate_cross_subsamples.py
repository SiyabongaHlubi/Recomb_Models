import argparse
import os
import copy

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# Base directories
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'models')
EVAL_BATCH_SIZE = 32

# Image preprocessing pipeline (must match training)
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def get_device():
    """Choose GPU / MPS / CPU device for evaluation."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def build_model(device, head_type='linear', trainable_depth=0):
    """Build the classifier model from a pretrained ResNet-50 backbone."""
    model = models.resnet50(weights='DEFAULT')
    
    # Freeze the convolutional feature extractor so only the classifier is trained.
    for param in model.layer1.parameters():
        param.requires_grad = False
    for param in model.layer2.parameters():
        param.requires_grad = False
    for param in model.layer3.parameters():
        param.requires_grad = False
    for param in model.layer4.parameters():
        param.requires_grad = False

    # Unfreeze the top N layers if trainable_depth > 0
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
    elif head_type == 'mlp':
        model.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 2)
        )
    elif head_type == 'mlp_dropout':
        model.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 2)
        )
    else:
        raise ValueError(f"Unknown head_type: {head_type}")
    
    return model.to(device)


def evaluate_model(model, dataloader, device):
    """Evaluate model on a dataset and return accuracy."""
    model.eval()
    running_corrects = 0
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels.data)
    
    accuracy = running_corrects.float() / len(dataloader.dataset)
    return accuracy.item()


def cross_evaluate(train_subsample, run_name='epochs_30', head_type='linear', trainable_depth=0):
    """
    Evaluate a model trained on one subsample across all other subsamples' test sets.
    This measures cross-subsample generalization as specified in the optimization plan.
    """
    print('=' * 80)
    print(f"Cross-evaluating model trained on: {train_subsample}")
    print(f"Run name: {run_name}")
    print(f"Head type: {head_type}")
    print(f"Trainable depth: {trainable_depth}")
    print('=' * 80)
    
    device = get_device()
    print('Device:', device)
    
    # Load the trained model
    model_path = os.path.join(OUTPUT_DIR, train_subsample, run_name, 'best_model_final.pth')
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return None
    
    model = build_model(device, head_type=head_type, trainable_depth=trainable_depth)
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Loaded model from {model_path}")
    
    # Get all available subsamples
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")
    
    all_subsamples = sorted([name for name in os.listdir(DATA_DIR) if name.startswith('subsampling_')])
    
    results = {}
    
    # Evaluate on each subsample's test set
    for target_subsample in all_subsamples:
        test_path = os.path.join(DATA_DIR, target_subsample, 'TEST')
        if not os.path.isdir(test_path):
            print(f"Skipping {target_subsample}: TEST folder not found")
            continue
        
        test_dataset = ImageFolder(root=test_path, transform=TRANSFORM)
        test_loader = DataLoader(test_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False)
        
        accuracy = evaluate_model(model, test_loader, device)
        results[target_subsample] = accuracy
        print(f"{target_subsample} TEST accuracy: {accuracy:.4f}")
    
    # Calculate statistics
    accuracies = list(results.values())
    mean_acc = sum(accuracies) / len(accuracies) if accuracies else 0.0
    std_acc = (sum((x - mean_acc) ** 2 for x in accuracies) / len(accuracies)) ** 0.5 if accuracies else 0.0
    
    print(f"\nCross-subsample mean accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    
    return {
        'train_subsample': train_subsample,
        'run_name': run_name,
        'results': results,
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Cross-subsample evaluation for ResNet-50')
    parser.add_argument('--train-subsample', required=True, 
                        help='Subsample the model was trained on (e.g. subsampling_01)')
    parser.add_argument('--run-name', default='epochs_30',
                        help='Run name/folder containing the model (default: epochs_30)')
    parser.add_argument('--head-type', default='linear',
                        help='Classifier head type: linear, mlp, or mlp_dropout (default: linear)')
    parser.add_argument('--trainable-depth', type=int, default=0,
                        help='Trainable depth: 0=frozen, 1-4=unfreeze layers (default: 0)')
    parser.add_argument('--all', action='store_true',
                        help='Cross-evaluate all trained subsamples against each other')
    args = parser.parse_args()
    
    if args.all:
        # Get all subsamples that have trained models
        all_subsamples = sorted([name for name in os.listdir(OUTPUT_DIR) if name.startswith('subsampling_')])
        all_results = []
        
        for subsample in all_subsamples:
            # Try to find the most recent run
            subsample_dir = os.path.join(OUTPUT_DIR, subsample)
            if os.path.isdir(subsample_dir):
                run_dirs = [d for d in os.listdir(subsample_dir) if os.path.isdir(os.path.join(subsample_dir, d))]
                if run_dirs:
                    # Use the first available run (could be made smarter)
                    run_name = run_dirs[0]
                    result = cross_evaluate(subsample, run_name, head_type=args.head_type, trainable_depth=args.trainable_depth)
                    if result:
                        all_results.append(result)
        
        # Print summary table
        if all_results:
            print('\n' + '=' * 80)
            print('CROSS-SUBSAMPLE EVALUATION SUMMARY')
            print('=' * 80)
            print(f"{'Train Subsample':<20} {'Run':<15} {'Mean Acc':<10} {'Std Acc':<10}")
            print('-' * 80)
            for r in all_results:
                print(f"{r['train_subsample']:<20} {r['run_name']:<15} {r['mean_accuracy']:<10.4f} {r['std_accuracy']:<10.4f}")
    else:
        result = cross_evaluate(args.train_subsample, args.run_name, head_type=args.head_type, trainable_depth=args.trainable_depth)
        if result:
            print(f"\nEvaluation complete for {args.train_subsample}")
