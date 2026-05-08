import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data = np.load("shelf_images.npz")
images = data["images"]       # (900, 64, 64), float32 in [0, 1]
labels = data["labels"]       # (900,), int64 in {0, 1, 2}
class_names = list(data["class_names"])  # ["normal", "damaged", "overloaded"]


def split_dataset(seed: int = 0):
    """Split the dataset into 70% train, 15% validation, 15% test."""
    n_samples = len(images)
    n_test = int(0.15 * n_samples)
    n_val = int(0.15 * n_samples)
    n_train = n_samples - n_test - n_val

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    X_train = torch.tensor(images[train_idx], dtype=torch.float32).unsqueeze(1)
    y_train = torch.tensor(labels[train_idx], dtype=torch.long)
    X_val = torch.tensor(images[val_idx], dtype=torch.float32).unsqueeze(1)
    y_val = torch.tensor(labels[val_idx], dtype=torch.long)
    X_test = torch.tensor(images[test_idx], dtype=torch.float32).unsqueeze(1)
    y_test = torch.tensor(labels[test_idx], dtype=torch.long)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), test_idx


def make_dataloader(X: torch.Tensor, y: torch.Tensor,
                    batch_size: int = 32, shuffle: bool = True, transform=None) -> DataLoader:
    if isinstance(X, torch.Tensor):
        # Convert back to numpy for custom dataset
        X_np = X.cpu().numpy()
        if X_np.ndim == 4:  # (batch, 1, 64, 64)
            X_np = X_np.squeeze(1)  # (batch, 64, 64)
    else:
        X_np = X
    
    y_np = y.cpu().numpy() if isinstance(y, torch.Tensor) else y
    dataset = ShelfImageDataset(X_np, y_np, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


class ShelfImageDataset(Dataset):
    """Custom dataset with optional augmentation for grayscale images."""
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Get image as numpy array (64, 64) with values in [0, 1]
        image = self.images[idx]
        
        # Convert to PIL Image for transforms (scale to 0-255)
        image_pil = Image.fromarray((image * 255).astype(np.uint8), mode='L')
        
        # Apply transforms if provided
        if self.transform:
            image_pil = self.transform(image_pil)
        else:
            image_pil = transforms.ToTensor()(image_pil)
        
        label = self.labels[idx]
        return image_pil, label


class ShelfCNN(nn.Module):
    """CNN with configurable conv layers, filters, and batchnorm after each conv."""
    def __init__(self, in_channels: int = 1, num_classes: int = 3, num_layers: int = 3, filters: int = 16):
        super().__init__()
        self.features = nn.Sequential()
        for i in range(num_layers):
            self.features.add_module(f'conv{i}', nn.Conv2d(in_channels if i == 0 else filters, filters, kernel_size=3, padding=1))
            self.features.add_module(f'bn{i}', nn.BatchNorm2d(filters))
            self.features.add_module(f'relu{i}', nn.ReLU(inplace=True))
            self.features.add_module(f'pool{i}', nn.MaxPool2d(kernel_size=2))
        
        # Compute flattened size
        dummy = torch.zeros(1, in_channels, 64, 64)
        with torch.no_grad():
            out = self.features(dummy)
            flattened_size = out.view(1, -1).size(1)
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor,
             criterion: nn.Module) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(X)
        loss = criterion(logits, y).item()
        acc = (logits.argmax(dim=1) == y).float().mean().item()
    return loss, acc


def train_model(model: nn.Module,
                train_loader: DataLoader,
                X_val: torch.Tensor,
                y_val: torch.Tensor,
                epochs: int = 30,
                lr: float = 1e-3,
                weight_decay: float = 0.0,
                early_stopping_patience: int = None) -> dict[str, list[float]]:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    metrics = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_loss = float('inf')
    patience_counter = 0

    # Epoch 0 evaluation before any training
    model.eval()  # Explicitly set to evaluation mode
    val_loss, val_acc = evaluate(model, X_val, y_val, criterion)
    metrics["train_loss"].append(float("nan"))
    metrics["train_acc"].append(float("nan"))
    metrics["val_loss"].append(val_loss)
    metrics["val_acc"].append(val_acc)
    best_val_loss = val_loss

    for epoch in range(1, epochs + 1):
        # Set model to training mode - enables dropout and batch norm updates
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)
            running_corrects += (logits.argmax(dim=1) == y_batch).sum().item()
            total += X_batch.size(0)

        train_loss = running_loss / total
        train_acc = running_corrects / total

        # Set model to evaluation mode - disables dropout
        model.eval()
        val_loss, val_acc = evaluate(model, X_val, y_val, criterion)

        metrics["train_loss"].append(train_loss)
        metrics["train_acc"].append(train_acc)
        metrics["val_loss"].append(val_loss)
        metrics["val_acc"].append(val_acc)

        # Early stopping
        if early_stopping_patience is not None:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch} with patience={early_stopping_patience}")
                    break

    return metrics


def plot_loss(metrics: dict[str, list[float]]):
    epochs = range(len(metrics["train_loss"]))
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, metrics["train_loss"], label="Train Loss", marker="o")
    plt.plot(epochs, metrics["val_loss"], label="Validation Loss", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Train vs Validation Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def build_model() -> tuple[nn.Module, nn.Module, optim.Optimizer]:
    model = ShelfCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    return model, criterion, optimizer


def build_resnet18(num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    """Load a pretrained ResNet-18 and replace its final FC layer for 3 classes."""
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    except AttributeError:
        model = models.resnet18(pretrained=pretrained)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def prepare_resnet_tensors(images_np: np.ndarray, transform) -> torch.Tensor:
    """Convert grayscale shelf images to transformed RGB tensors for ResNet."""
    tensors = []
    for image in images_np:
        image_pil = Image.fromarray((image * 255).astype(np.uint8), mode='L').convert('RGB')
        tensors.append(transform(image_pil))
    return torch.stack(tensors)


def visualize_conv_filters(model: nn.Module, layer_idx: int = 0):
    """Visualize the learned filters from a convolutional layer as a grid of images.
    
    Args:
        model: The trained model
        layer_idx: Index of the conv layer to visualize (0 for first layer)
    """
    # Extract conv layers from the model
    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    
    if layer_idx >= len(conv_layers):
        print(f"Error: Model only has {len(conv_layers)} conv layers")
        return
    
    conv_layer = conv_layers[layer_idx]
    filters = conv_layer.weight.data.cpu()  # Shape: (out_channels, in_channels, height, width)
    
    num_filters = filters.shape[0]
    in_channels = filters.shape[1]
    filter_size = filters.shape[2]
    
    print(f"\nVisualizing Conv Layer {layer_idx}:")
    print(f"  Number of filters: {num_filters}")
    print(f"  Input channels: {in_channels}")
    print(f"  Filter size: {filter_size}x{filter_size}")
    
    # For grayscale input (in_channels=1), visualize each filter directly
    if in_channels == 1:
        # Remove the channel dimension
        filters_to_viz = filters.squeeze(1)  # (num_filters, height, width)
    else:
        # For multi-channel, take mean across channels
        filters_to_viz = filters.mean(dim=1)  # (num_filters, height, width)
    
    # Normalize filters for visualization
    filters_min = filters_to_viz.min()
    filters_max = filters_to_viz.max()
    filters_normalized = (filters_to_viz - filters_min) / (filters_max - filters_min + 1e-8)
    
    # Create grid
    grid_size = int(np.ceil(np.sqrt(num_filters)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    axes = axes.flatten()
    
    for idx in range(num_filters):
        ax = axes[idx]
        filter_img = filters_normalized[idx].numpy()
        ax.imshow(filter_img, cmap='viridis')
        ax.set_title(f'Filter {idx}', fontsize=8)
        ax.axis('off')
    
    # Hide extra subplots
    for idx in range(num_filters, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle(f'Learned Filters - Conv Layer {layer_idx} (Input: {filter_size}x{filter_size})', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def detailed_evaluation(model: nn.Module, 
                       X_test: torch.Tensor, 
                       y_test: torch.Tensor, 
                       images_test: np.ndarray,
                       class_names: list,
                       criterion: nn.Module):
    """Comprehensive evaluation with metrics, confusion matrix, and example predictions."""
    model.eval()
    
    with torch.no_grad():
        logits = model(X_test)
        predictions = logits.argmax(dim=1).cpu().numpy()
    
    y_test_np = y_test.cpu().numpy()
    
    # Overall accuracy
    overall_acc = accuracy_score(y_test_np, predictions)
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test_np, predictions, average=None, zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(y_test_np, predictions)
    
    # Print results
    print("\n" + "="*70)
    print("TEST SET EVALUATION - REGULARIZED MODEL")
    print("="*70)
    print(f"\nOverall Test Accuracy: {overall_acc:.4f}")
    
    print("\nPer-Class Metrics:")
    print("-" * 70)
    print(f"{'Class':<15} {'Precision':<15} {'Recall':<15} {'F1-Score':<15} {'Support':<10}")
    print("-" * 70)
    for i, class_name in enumerate(class_names):
        print(f"{class_name:<15} {precision[i]:<15.4f} {recall[i]:<15.4f} {f1[i]:<15.4f} {int(support[i]):<10}")
    print("-" * 70)
    print(f"{'Macro Avg':<15} {precision.mean():<15.4f} {recall.mean():<15.4f} {f1.mean():<15.4f} {int(support.sum()):<10}")
    print("="*70)
    
    # Confusion matrix visualization
    plt.figure(figsize=(8, 6))
    im = plt.imshow(cm, cmap='Blues', aspect='auto')
    plt.colorbar(im, label='Count')
    plt.xticks(range(len(class_names)), class_names)
    plt.yticks(range(len(class_names)), class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix - Regularized Model')
    
    # Add text annotations
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max()/2 else 'black')
    
    plt.tight_layout()
    plt.show()
    
    # Find correctly and incorrectly classified examples
    correct_mask = predictions == y_test_np
    incorrect_mask = predictions != y_test_np
    
    correct_indices = np.where(correct_mask)[0]
    incorrect_indices = np.where(incorrect_mask)[0]
    
    # Use the raw grayscale test images for display
    test_images_display = images_test
    
    # Display correctly classified examples
    print("\nCORRECTLY CLASSIFIED EXAMPLES (up to 5):")
    print("-" * 70)
    num_correct_display = min(5, len(correct_indices))
    fig, axes = plt.subplots(1, num_correct_display, figsize=(15, 3))
    if num_correct_display == 1:
        axes = [axes]
    
    for idx, (ax, i) in enumerate(zip(axes, correct_indices[:num_correct_display])):
        ax.imshow(test_images_display[i], cmap='gray')
        true_label = class_names[y_test_np[i]]
        pred_label = class_names[predictions[i]]
        ax.set_title(f'True: {true_label}\nPred: {pred_label}', fontsize=10, color='green')
        ax.axis('off')
    
    plt.suptitle('Correctly Classified Examples', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    for i, idx in enumerate(correct_indices[:5]):
        true_label = class_names[y_test_np[idx]]
        pred_label = class_names[predictions[idx]]
        print(f"  {i+1}. True: {true_label:12s} | Predicted: {pred_label}")
    
    # Display misclassified examples
    if len(incorrect_indices) > 0:
        print("\nMISCLASSIFIED EXAMPLES (up to 5):")
        print("-" * 70)
        num_incorrect_display = min(5, len(incorrect_indices))
        fig, axes = plt.subplots(1, num_incorrect_display, figsize=(15, 3))
        if num_incorrect_display == 1:
            axes = [axes]
        
        for idx, (ax, i) in enumerate(zip(axes, incorrect_indices[:num_incorrect_display])):
            ax.imshow(test_images_display[i], cmap='gray')
            true_label = class_names[y_test_np[i]]
            pred_label = class_names[predictions[i]]
            ax.set_title(f'True: {true_label}\nPred: {pred_label}', fontsize=10, color='red')
            ax.axis('off')
        
        plt.suptitle('Misclassified Examples', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        for i, idx in enumerate(incorrect_indices[:5]):
            true_label = class_names[y_test_np[idx]]
            pred_label = class_names[predictions[idx]]
            print(f"  {i+1}. True: {true_label:12s} | Predicted: {pred_label} (INCORRECT)")
    else:
        print("\nNo misclassified examples!")
    
    print("="*70)


if __name__ == "__main__":
    (X_train, y_train), (X_val, y_val), (X_test, y_test), test_idx = split_dataset(seed=0)
    X_val = X_val.to(device)
    y_val = y_val.to(device)
    X_test = X_test.to(device)
    y_test = y_test.to(device)
    
    # Get actual test images for visualization
    images_test = images[test_idx]

    # Create data augmentation pipeline for training data
    train_transforms = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor(),
    ])
    
    # No augmentation for validation/test
    val_transforms = transforms.Compose([
        transforms.ToTensor(),
    ])

    # Create dataloaders with and without augmentation
    train_loader_aug = make_dataloader(X_train, y_train, batch_size=32, shuffle=True, transform=train_transforms)
    train_loader_no_aug = make_dataloader(X_train, y_train, batch_size=32, shuffle=True, transform=val_transforms)

    print("="*60)
    print("Training WITH regularization (dropout + weight decay + augmentation)")
    print("="*60)
    model_with_reg = ShelfCNN(num_layers=4, filters=16).to(device)
    metrics_with_reg = train_model(
        model_with_reg, 
        train_loader_aug, 
        X_val, 
        y_val, 
        epochs=30, 
        lr=1e-3,
        weight_decay=1e-4,
        early_stopping_patience=15
    )

    print("\n" + "="*60)
    print("Training WITHOUT regularization (no dropout, no weight decay, no augmentation)")
    print("="*60)
    # Create a model without dropout for comparison
    model_no_reg = ShelfCNN(num_layers=4, filters=16).to(device)
    # Temporarily remove dropout by setting it to 0
    for module in model_no_reg.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    
    metrics_no_reg = train_model(
        model_no_reg, 
        train_loader_no_aug, 
        X_val, 
        y_val, 
        epochs=30, 
        lr=1e-3,
        weight_decay=0.0,
        early_stopping_patience=None
    )

    # Visualize learned filters from the first convolutional layer
    print("\n" + "="*60)
    print("Visualizing Learned Filters from First Conv Layer")
    print("="*60)
    visualize_conv_filters(model_with_reg, layer_idx=0)

    # Plot comparison
    print("\nPlotting training vs validation accuracy curves...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot with regularization
    epochs_with_reg = range(len(metrics_with_reg["train_acc"]))
    axes[0].plot(epochs_with_reg, metrics_with_reg["train_acc"], label="Train Acc", marker="o", markersize=3)
    axes[0].plot(epochs_with_reg, metrics_with_reg["val_acc"], label="Val Acc", marker="s", markersize=3)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("WITH Regularization\n(Dropout=0.5, Weight Decay=1e-4, Augmentation)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)
    
    # Plot without regularization
    epochs_no_reg = range(len(metrics_no_reg["train_acc"]))
    axes[1].plot(epochs_no_reg, metrics_no_reg["train_acc"], label="Train Acc", marker="o", markersize=3)
    axes[1].plot(epochs_no_reg, metrics_no_reg["val_acc"], label="Val Acc", marker="s", markersize=3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("WITHOUT Regularization\n(No Dropout, No Weight Decay, No Augmentation)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    plt.show()

    # Evaluate on test set
    model_with_reg.eval()
    test_loss_with_reg, test_acc_with_reg = evaluate(model_with_reg, X_test, y_test, nn.CrossEntropyLoss())
    
    model_no_reg.eval()
    test_loss_no_reg, test_acc_no_reg = evaluate(model_no_reg, X_test, y_test, nn.CrossEntropyLoss())
    
    print("\n" + "="*60)
    print("Test Results")
    print("="*60)
    print(f"WITH Regularization   - Test Loss: {test_loss_with_reg:.4f}, Test Accuracy: {test_acc_with_reg:.3f}")
    print(f"WITHOUT Regularization - Test Loss: {test_loss_no_reg:.4f}, Test Accuracy: {test_acc_no_reg:.3f}")

    print("\n" + "="*60)
    print("Fine-tuning pretrained ResNet-18 on the shelf dataset")
    print("="*60)

    resnet_train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2),
        transforms.Lambda(lambda img: img.convert('RGB')),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    resnet_eval_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Lambda(lambda img: img.convert('RGB')),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Use proper validation/test tensors transformed for ResNet
    _, (X_val_orig, y_val_orig), (X_test_orig, y_test_orig), _ = split_dataset(seed=0)
    X_val_resnet = prepare_resnet_tensors(X_val_orig.squeeze(1).cpu().numpy(), resnet_eval_transforms)
    X_test_resnet = prepare_resnet_tensors(X_test_orig.squeeze(1).cpu().numpy(), resnet_eval_transforms)

    model_resnet = build_resnet18(num_classes=3, pretrained=True).to(device)
    optimizer_resnet = optim.Adam(model_resnet.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion_resnet = nn.CrossEntropyLoss()

    train_loader_resnet = make_dataloader(X_train, y_train, batch_size=32, shuffle=True, transform=resnet_train_transforms)

    resnet_metrics = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val = float('inf')
    patience = 10
    patience_counter = 0

    for epoch in range(1, 21):
        model_resnet.train()
        running_loss = 0.0
        running_corrects = 0
        total = 0

        for X_batch, y_batch in train_loader_resnet:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model_resnet(X_batch)
            loss = criterion_resnet(logits, y_batch)
            optimizer_resnet.zero_grad()
            loss.backward()
            optimizer_resnet.step()

            running_loss += loss.item() * X_batch.size(0)
            running_corrects += (logits.argmax(dim=1) == y_batch).sum().item()
            total += X_batch.size(0)

        train_loss = running_loss / total
        train_acc = running_corrects / total

        model_resnet.eval()
        with torch.no_grad():
            logits_val = model_resnet(X_val_resnet.to(device))
            val_loss = criterion_resnet(logits_val, y_val.to(device)).item()
            val_acc = (logits_val.argmax(dim=1) == y_val.to(device)).float().mean().item()

        resnet_metrics["train_loss"].append(train_loss)
        resnet_metrics["train_acc"].append(train_acc)
        resnet_metrics["val_loss"].append(val_loss)
        resnet_metrics["val_acc"].append(val_acc)

        print(f"ResNet Epoch {epoch:2d}: train_loss={train_loss:.4f}, train_acc={train_acc:.3f}, val_loss={val_loss:.4f}, val_acc={val_acc:.3f}")

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"ResNet early stopping at epoch {epoch} with patience={patience}")
                break

    # Evaluate the ResNet on the held-out test set
    model_resnet.eval()
    with torch.no_grad():
        logits_test = model_resnet(X_test_resnet.to(device))
        test_loss_resnet = criterion_resnet(logits_test, y_test.to(device)).item()
        test_acc_resnet = (logits_test.argmax(dim=1) == y_test.to(device)).float().mean().item()

    print("\n" + "="*60)
    print("ResNet-18 Fine-Tuning Results")
    print("="*60)
    print(f"Final ResNet Test Loss: {test_loss_resnet:.4f}, Test Accuracy: {test_acc_resnet:.3f}")

    # Detailed metrics for ResNet
    print("\nResNet validation/train curves saved in metrics structure.")

    # Detailed evaluation with metrics, confusion matrix, and examples for the fine-tuned ResNet
    detailed_evaluation(model_resnet, X_test_resnet, y_test, images_test, class_names, nn.CrossEntropyLoss())

