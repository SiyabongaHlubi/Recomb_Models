import argparse
import copy
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# Base directories and training hyperparameters
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(BASE_DIR, os.pardir))
DATA_DIR = os.path.join(WORKSPACE_ROOT, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'models')
BATCH_SIZE = 52
LEARNING_RATE = 1e-4
NUM_EPOCHS = 30
CHECKPOINT_INTERVAL = 5

# Image preprocessing pipeline used for all datasets.
# Resize images, center crop to 224x224, convert to tensor, and normalize using ImageNet stats.
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def get_device():
    """Choose GPU / MPS / CPU device for training."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def get_subsample_list():
    """Return all subsample dataset folders under the main data directory."""
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    subsamples = [name for name in os.listdir(DATA_DIR) if name.startswith('subsampling_')]
    return sorted(subsamples)


def build_model(device, head_type='linear', trainable_depth=0, dropout_rate=0.0):
    """Build the classifier model from a pretrained ResNet-50 backbone.
    
    Args:
        device: Device to load model on
        head_type: Type of classifier head ('linear', 'mlp', 'mlp_dropout')
        trainable_depth: Number of top layers to unfreeze (0=frozen backbone, 4=unfreeze all)
        dropout_rate: Dropout rate for MLP head (0.0 = no dropout)
    """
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

    # Replace the final fully-connected layer with a binary classifier.
    num_ftrs = model.fc.in_features
    
    if head_type == 'linear':
        # Baseline: single linear layer
        model.fc = nn.Linear(num_ftrs, 2)
    elif head_type == 'mlp':
        # MLP with hidden layer (dropout_rate parameter controls dropout)
        if dropout_rate > 0:
            model.fc = nn.Sequential(
                nn.Linear(num_ftrs, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(512, 2)
            )
        else:
            model.fc = nn.Sequential(
                nn.Linear(num_ftrs, 512),
                nn.ReLU(inplace=True),
                nn.Linear(512, 2)
            )
    elif head_type == 'mlp_dropout':
        # MLP with dropout (legacy, use mlp with dropout_rate instead)
        model.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 2)
        )
    else:
        raise ValueError(f"Unknown head_type: {head_type}")

    return model.to(device)


def load_checkpoint(checkpoint_dir, model, optimizer, device):
    """Load a checkpoint if one exists, and return start epoch and best accuracy."""
    checkpoint_files = [
        f for f in os.listdir(checkpoint_dir)
        if f.startswith('checkpoint_epoch_') and f.endswith('.pth')
    ]

    # No checkpoint found -> start from scratch.
    if not checkpoint_files:
        return 0, 0.0, copy.deepcopy(model.state_dict())

    # Find the latest epoch checkpoint file by epoch number.
    latest_file = max(
        checkpoint_files,
        key=lambda name: int(name.replace('checkpoint_epoch_', '').replace('.pth', ''))
    )
    checkpoint_path = os.path.join(checkpoint_dir, latest_file)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    start_epoch = checkpoint['epoch'] + 1
    best_acc = checkpoint.get('best_acc', 0.0)
    best_model_wts = checkpoint.get('best_model_wts', copy.deepcopy(model.state_dict()))

    print(f"Resuming from checkpoint {checkpoint_path} at epoch {start_epoch} with best_acc {best_acc:.4f}")
    return start_epoch, best_acc, best_model_wts


def train_subsample(subsample, force=False, num_epochs=None, run_name=None, learning_rate=None, optimizer_name='adam', head_type='linear', trainable_depth=0, weight_decay=0.0, dropout_rate=0.0, scheduler_type='constant', max_batches=None):
    """Train a single subsample dataset and save the best model."""
    print('=' * 80)
    print(f"Processing subsample: {subsample}")
    print('=' * 80)

    # Validate required dataset directories exist for this subsample.
    subsample_dir = os.path.join(DATA_DIR, subsample)
    train_path = os.path.join(subsample_dir, 'TRAIN')
    val_path = os.path.join(subsample_dir, 'VALIDATION')
    test_path = os.path.join(subsample_dir, 'TEST')
    for path in (train_path, val_path, test_path):
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Expected dataset path missing: {path}")

    # Determine number of epochs and create the output directory for checkpoints and final model.
    local_num_epochs = num_epochs if num_epochs is not None else NUM_EPOCHS
    output_dir = os.path.join(OUTPUT_DIR, subsample, run_name if run_name else f'epochs_{local_num_epochs}')
    os.makedirs(output_dir, exist_ok=True)

    best_model_path = os.path.join(output_dir, 'best_model_final.pth')

    # Skip if the final model already exists unless forced to retrain.
    if os.path.exists(best_model_path) and not force:
        print(f"Best model already exists for {subsample}: {best_model_path}")
        return

    # Load datasets from folder structure using ImageFolder.
    train_dataset = ImageFolder(root=train_path, transform=TRANSFORM)
    val_dataset = ImageFolder(root=val_path, transform=TRANSFORM)
    test_dataset = ImageFolder(root=test_path, transform=TRANSFORM)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")
    print(f"Test samples:  {len(test_dataset)}")
    print("Classes:", train_dataset.classes)

    device = get_device()
    print('Device:', device)

    model = build_model(device, head_type=head_type, trainable_depth=trainable_depth, dropout_rate=dropout_rate)
    criterion = nn.CrossEntropyLoss()
    actual_lr = learning_rate if learning_rate is not None else LEARNING_RATE
    print(f"Using classifier head: {head_type}")
    print(f"Trainable depth: {trainable_depth} (0=frozen backbone, 4=unfreeze all)")
    print(f"Dropout rate: {dropout_rate}")
    
    # Create optimizer based on specified type
    # If trainable_depth > 0, include backbone parameters in optimizer
    if trainable_depth > 0:
        params_to_train = list(model.fc.parameters())
        if trainable_depth >= 4:
            params_to_train.extend(model.layer4.parameters())
        if trainable_depth >= 3:
            params_to_train.extend(model.layer3.parameters())
        if trainable_depth >= 2:
            params_to_train.extend(model.layer2.parameters())
        if trainable_depth >= 1:
            params_to_train.extend(model.layer1.parameters())
    else:
        params_to_train = model.fc.parameters()
    
    if optimizer_name.lower() == 'adam':
        optimizer = optim.Adam(params_to_train, lr=actual_lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == 'adamw':
        optimizer = optim.AdamW(params_to_train, lr=actual_lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == 'sgd':
        optimizer = optim.SGD(params_to_train, lr=actual_lr, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    print(f"Using optimizer: {optimizer_name}, learning rate: {actual_lr}, weight_decay: {weight_decay}")
    print(f"LR scheduler: {scheduler_type}")

    # Create learning rate scheduler
    scheduler = None
    if scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=local_num_epochs)
    elif scheduler_type == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    elif scheduler_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=5)
    elif scheduler_type == 'constant':
        scheduler = None
    else:
        raise ValueError(f"Unknown scheduler_type: {scheduler_type}")

    # Resume from the latest checkpoint if one exists.
    start_epoch, best_acc, best_model_wts = load_checkpoint(output_dir, model, optimizer, device)

    # Main training loop: alternate between training and validation each epoch.
    for epoch in range(start_epoch, local_num_epochs):
        print(f"Epoch {epoch}/{local_num_epochs - 1}")
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
                loader = train_loader
            else:
                model.eval()
                loader = val_loader

            running_loss = 0.0
            running_corrects = 0
            seen = 0

            # Iterate over batches in the selected phase.
            for batch_idx, (inputs, labels) in enumerate(loader):
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                seen += inputs.size(0)

                if batch_idx % 10 == 0 or batch_idx + 1 == len(loader):
                    print(f"  {phase} batch {batch_idx + 1}/{len(loader)} loss={loss.item():.4f}")

                if max_batches is not None and batch_idx + 1 >= max_batches:
                    break

            epoch_loss = running_loss / max(seen, 1)
            epoch_acc = running_corrects.float() / max(seen, 1)
            epoch_acc_value = epoch_acc.item()
            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc_value:.4f}")
            if max_batches is not None:
                print(f"  debug: processed {seen} samples over {min(max_batches, len(loader))} batches")

            # Track the best validation weights.
            if phase == 'val' and epoch_acc_value > best_acc:
                best_acc = epoch_acc_value
                best_model_wts = copy.deepcopy(model.state_dict())

        # Step the scheduler (for plateau scheduler, step with val accuracy)
        if scheduler is not None:
            if scheduler_type == 'plateau':
                scheduler.step(best_acc)
            else:
                scheduler.step()

        # Save periodic checkpoints as well as the final epoch checkpoint.
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0 or epoch == local_num_epochs - 1:
            checkpoint_path = os.path.join(output_dir, f"checkpoint_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'best_model_wts': best_model_wts,
            }, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
        print()

    print(f"Training complete for {subsample}. Best validation acc: {best_acc:.4f}")

    # Save the best performing model weights found during validation.
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), best_model_path)
    print(f"Best model saved to {best_model_path}")

    # Return best validation accuracy and path for external orchestrators.
    return best_acc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train ResNet-50 on multiple subsampling datasets')
    parser.add_argument('--subsamples', nargs='+', help='Specific subsample folders to train (e.g. subsampling_09)')
    parser.add_argument('--all', action='store_true', help='Train all subsamples')
    parser.add_argument('--force', action='store_true', help='Retrain even if best model already exists')
    parser.add_argument('--num-epochs', type=int, help='Override number of training epochs')
    parser.add_argument('--run-name', type=str, help='Optional run name to create a dedicated output folder')
    parser.add_argument('--learning-rate', type=float, default=None, help='Override learning rate')
    parser.add_argument('--optimizer-name', type=str, default='adam', help='Optimizer: adam, adamw, sgd')
    parser.add_argument('--head-type', type=str, default='linear', help='Classifier head: linear, mlp, mlp_dropout')
    parser.add_argument('--trainable-depth', type=int, default=0, help='Number of backbone layers to unfreeze (0-4)')
    parser.add_argument('--weight-decay', type=float, default=0.0, help='Weight decay for optimizer')
    parser.add_argument('--dropout-rate', type=float, default=0.0, help='Dropout rate for MLP classifier')
    parser.add_argument('--scheduler-type', type=str, default='constant', help='Scheduler: constant, cosine, step, plateau')
    parser.add_argument('--max-batches', type=int, default=None, help='Optional debug limit for batches per phase')
    args = parser.parse_args()

    if not args.all and not args.subsamples:
        parser.error('Either --all or --subsamples must be provided.')

    available_subsamples = get_subsample_list()
    subsamples = args.subsamples if args.subsamples else available_subsamples
    for subsample in subsamples:
        if subsample not in available_subsamples:
            print(f"Skipping unknown subsample: {subsample}")
            continue
        best_acc = train_subsample(
            subsample,
            force=args.force,
            num_epochs=args.num_epochs,
            run_name=args.run_name,
            learning_rate=args.learning_rate,
            optimizer_name=args.optimizer_name,
            head_type=args.head_type,
            trainable_depth=args.trainable_depth,
            weight_decay=args.weight_decay,
            dropout_rate=args.dropout_rate,
            scheduler_type=args.scheduler_type,
            max_batches=args.max_batches,
        )
        if best_acc is not None:
            print(f"Finished {subsample} (run: {args.run_name or args.num_epochs or NUM_EPOCHS}). Best val acc: {best_acc:.4f}")

    print('Done.')
