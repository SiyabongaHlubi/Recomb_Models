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
OUTPUT_DIR = os.path.join(BASE_DIR, 'model_checkpoints')
BATCH_SIZE = 52
LEARNING_RATE = 1e-4
NUM_EPOCHS = 200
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


def build_model(device):
    """Build the classifier model from a pretrained VGG16 backbone."""
    model = models.vgg16(weights='DEFAULT')

    # Freeze the convolutional feature extractor so only the classifier is trained.
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace the final fully-connected layer with a binary classifier.
    num_ftrs = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(num_ftrs, 2)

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


def train_subsample(subsample, force=False, max_batches=None):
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

    # Create the output directory for checkpoints and final model.
    output_dir = os.path.join(OUTPUT_DIR, subsample)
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

    model = build_model(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE)

    # Resume from the latest checkpoint if one exists.
    start_epoch, best_acc, best_model_wts = load_checkpoint(output_dir, model, optimizer, device)

    # Main training loop: alternate between training and validation each epoch.
    for epoch in range(start_epoch, NUM_EPOCHS):
        print(f"Epoch {epoch}/{NUM_EPOCHS - 1}")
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

        # Save periodic checkpoints as well as the final epoch checkpoint.
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0 or epoch == NUM_EPOCHS - 1:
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train VGG16 on multiple subsampling datasets')
    parser.add_argument('--subsamples', nargs='+', help='Specific subsample folders to train (e.g. subsampling_09)')
    parser.add_argument('--all', action='store_true', help='Train all subsamples')
    parser.add_argument('--force', action='store_true', help='Retrain even if best model already exists')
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
        train_subsample(subsample, force=args.force, max_batches=args.max_batches)

    print('Done.')
