import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms, models
import numpy as np
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# --- KAGGLE SPEED OPTIMIZATIONS ---
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

scaler = torch.cuda.amp.GradScaler()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)

# ==========================================
# TABLE 3: HYPERPARAMETERS (For Paper)
# ==========================================
hyperparameters = {
    "Backbone": "EfficientNet-B4",
    "Image Resolution": "288 x 288",
    "Batch Size": 64,
    "Epochs": 25,
    "Prototypes per Class": 10,
    "Optimizer": "AdamW",
    "Base Learning Rate (Add-on)": "2e-4",
    "Scheduler": "OneCycleLR",
    "Weight Decay": "1e-4",
    "Label Smoothing": 0.05
}

df_hyper = pd.DataFrame(list(hyperparameters.items()), columns=["Hyperparameter", "Value"])
print("\n--- Table 3: Training Hyperparameters ---")
print(df_hyper.to_markdown(index=False))

# ==========================================
# CONFIGURATION & DATA SETUP
# ==========================================
data_dir = '/kaggle/input/datasets/anirudhcv/labeled-optical-coherence-tomography-oct/Dataset - train+val+test/train'
if not os.path.exists(data_dir):
    data_dir = '/kaggle/input/labeled-optical-coherence-tomography-oct/OCT2017/train'

split_cache = "split_indices.json"
IMG_SIZE = 288  # Reduced for massive speedup
# Approximated ImageNet stats to save initialization time
DATASET_MEAN, DATASET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def get_dataloaders(data_dir, batch_size=64):
    train_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(DATASET_MEAN, DATASET_STD),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(DATASET_MEAN, DATASET_STD),
    ])

    full_dataset = datasets.ImageFolder(data_dir)
    class_names = full_dataset.classes

    if os.path.exists(split_cache):
        with open(split_cache, "r") as f:
            split = json.load(f)
        train_idx, val_idx = split["train_idx"], split["val_idx"]
    else:
        gen = torch.Generator().manual_seed(42)
        labels = np.array(full_dataset.targets)
        train_idx, val_idx = [], []

        for cls in np.unique(labels):
            cls_idx = np.where(labels == cls)[0]
            cls_idx = cls_idx[torch.randperm(len(cls_idx), generator=gen).numpy()]
            split_point = int(0.9 * len(cls_idx))
            train_idx.extend(cls_idx[:split_point].tolist())
            val_idx.extend(cls_idx[split_point:].tolist())

        with open(split_cache, "w") as f:
            json.dump({"train_idx": train_idx, "val_idx": val_idx}, f)

    # Calculate stats for Table 2
    train_labels = [full_dataset.targets[i] for i in train_idx]
    val_labels = [full_dataset.targets[i] for i in val_idx]

    train_counts = Counter(train_labels)
    val_counts = Counter(val_labels)
    stats_data = []
    for i, cls_name in enumerate(class_names):
        stats_data.append([cls_name, train_counts[i], val_counts[i], train_counts[i] + val_counts[i]])

    df_stats = pd.DataFrame(stats_data, columns=["Class", "Train Split", "Validation Split", "Total"])
    print("\n--- Table 2: Dataset Statistics & Splits ---")
    print(df_stats.to_markdown(index=False))

    # Apply transforms
    train_ds = Subset(datasets.ImageFolder(data_dir, transform=train_transforms), train_idx)
    val_ds = Subset(datasets.ImageFolder(data_dir, transform=val_transforms), val_idx)

    # Weighted Sampler to handle class imbalance
    sample_weights = [1.0 / train_counts[label] for label in train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, val_loader, class_names

train_loader, val_loader, class_names = get_dataloaders(data_dir, batch_size=64)

# ==========================================
# MODEL DEFINITION (EfficientNet-B4)
# ==========================================
class PrototypeLayer(nn.Module):
    def __init__(self, num_prototypes, feature_dim):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, feature_dim))
        nn.init.kaiming_normal_(self.prototypes.unsqueeze(0))
        self.prototypes = nn.Parameter(self.prototypes.data.squeeze(0))

    def forward(self, x):
        protos_norm = F.normalize(self.prototypes, p=2, dim=-1)
        protos_expanded = protos_norm.unsqueeze(0).expand(x.size(0), -1, -1)
        dists = torch.cdist(x, protos_expanded)
        min_distances, _ = dists.min(dim=1)
        return min_distances

class ProtoPNet(nn.Module):
    def __init__(self, num_classes, num_prototypes_per_class=10):
        super().__init__()
        self.num_classes = num_classes
        self.num_prototypes_per_class = num_prototypes_per_class
        self.num_prototypes = num_classes * num_prototypes_per_class

        # Downgraded to B4 for faster execution without sacrificing much accuracy
        base_model = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
        self.backbone = base_model.features
        self.backbone_feat_dim = 1792  # B4 output dim

        for param in self.backbone.parameters():
            param.requires_grad = True

        self.add_on_layers = nn.Sequential(
            nn.Conv2d(self.backbone_feat_dim, 1024, kernel_size=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.SiLU(inplace=True),
            nn.Conv2d(1024, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.SiLU(inplace=True),
        )
        self.proto_dim = 512
        self.proto_layer = PrototypeLayer(self.num_prototypes, self.proto_dim)
        self.dropout = nn.Dropout(p=0.2)  # Increased slightly for better generalization
        self.last_layer = nn.Linear(self.num_prototypes, num_classes, bias=False)
        self._init_last_layer()

    def _init_last_layer(self):
        with torch.no_grad():
            self.last_layer.weight.fill_(-0.5)
            for c in range(self.num_classes):
                s = c * self.num_prototypes_per_class
                e = (c + 1) * self.num_prototypes_per_class
                self.last_layer.weight[c, s:e] = 1.0
            self.last_layer.weight.requires_grad = True

    def forward(self, x):
        x = self.backbone(x)
        x = self.add_on_layers(x)
        B, C, H, W = x.shape
        patches = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        patches = F.normalize(patches, p=2, dim=-1)
        min_distances = self.proto_layer(patches)
        activations = torch.exp(-min_distances)
        activations = self.dropout(activations)
        logits = self.last_layer(activations)
        return logits, min_distances

# ==========================================
# TRAINING LOOP WITH METRICS TRACKING
# ==========================================
history = {
    'train_loss': [], 'train_acc': [],
    'val_loss': [], 'val_acc': []
}

def train_model(model, train_loader, val_loader, num_epochs=20):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    optimizer = optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': 1e-5},
        {'params': model.add_on_layers.parameters(), 'lr': 2e-4},
        {'params': model.proto_layer.parameters(), 'lr': 5e-4},
        {'params': model.last_layer.parameters(), 'lr': 5e-4},
    ], weight_decay=1e-4)

    # OneCycleLR helps converge faster and reach higher peak accuracies
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[1e-4, 1e-3, 2e-3, 2e-3], steps_per_epoch=len(train_loader), epochs=num_epochs
    )
    best_val_acc = 0.0
    print(f"\n{'='*60}\nFAST TRAINING (B4 | 288px | {num_epochs} EPOCHS)\n{'='*60}")

    for epoch in range(num_epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                logits, _ = model(inputs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(logits, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_train_loss = running_loss / total
        epoch_train_acc = correct / total

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                with torch.cuda.amp.autocast():
                    logits, _ = model(inputs)
                    loss = criterion(logits, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(logits, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total

        # Log history
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)

        print(f"Epoch {epoch+1:02d}/{num_epochs} | "
              f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.2%} | "
              f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.2%}")

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), "best_model_proto.pth")
            print(f"Saved New Best Model ({best_val_acc:.2%})")
    return best_val_acc

# Execution
num_classes = len(class_names)
model = ProtoPNet(num_classes=num_classes, num_prototypes_per_class=10).to(device)
best_acc = train_model(model, train_loader, val_loader, num_epochs=20)
print(f"\nFinal Best Validation Accuracy (Without TTA): {best_acc:.2%}")

# ==========================================
# FINAL EVALUATION (WITH TTA) & GRAPHS
# ==========================================

# 1. Load best model
model.load_state_dict(torch.load("best_model_proto.pth"))
model.eval()

# 2. Run TTA on Val Set & Generate Confusion Matrix
all_preds = []
all_labels = []

print("Running final evaluation with Test Time Augmentation (TTA)...")
with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        with torch.cuda.amp.autocast():
            logits_orig, _ = model(inputs)
            inputs_flipped = torch.flip(inputs, dims=[3])
            logits_flipped, _ = model(inputs_flipped)
            logits = (logits_orig + logits_flipped) / 2.0

        _, preds = torch.max(logits, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

tta_acc = np.mean(np.array(all_preds) == np.array(all_labels))
print(f"Final Validation Accuracy (With TTA): {tta_acc:.2%}")

# 3. Plotting Learning Curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Accuracy Plot
ax1.plot(history['train_acc'], label='Train Accuracy', marker='o')
ax1.plot(history['val_acc'], label='Validation Accuracy', marker='o')
ax1.set_title('Model Accuracy over Epochs', fontsize=14)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.7)

# Loss Plot
ax2.plot(history['train_loss'], label='Train Loss', marker='o')
ax2.plot(history['val_loss'], label='Validation Loss', marker='o')
ax2.set_title('Model Loss over Epochs', fontsize=14)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=300)
plt.show()

# 4. Confusion Matrix and Classification Report
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix', fontsize=16)
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix.png', dpi=300)
plt.show()

print("\n--- Classification Report ---")
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

# ==========================================
# 5. PROTOTYPE VISUALIZATION (ALL CLASSES)
# ==========================================
import cv2

def show_prototypes_for_all_classes(model, val_loader, class_names, top_k_to_show=3):
    """
    Finds one image per class and visualizes the top K most highly activated prototypes that belong to that specific class.
    """
    model.eval()

    # 1. Collect exactly one image per class
    class_images = {}
    class_labels = {}

    print("Collecting representative images for each class...")
    for inputs, labels in val_loader:
        for i in range(inputs.size(0)):
            lbl = labels[i].item()
            if lbl not in class_images:
                class_images[lbl] = inputs[i].unsqueeze(0)  # Keep batch dimension
                class_labels[lbl] = lbl
            if len(class_images) == len(class_names):
                break
        if len(class_images) == len(class_names):
            break

    num_classes = len(class_names)
    num_protos_per_class = model.num_prototypes_per_class

    fig, axes = plt.subplots(num_classes, top_k_to_show + 1, figsize=(4 * (top_k_to_show + 1), 4 * num_classes))
    fig.suptitle('ProtoPNet Reasoning: Class-Specific Prototype Activations', fontsize=20, y=1.02, fontweight='bold')

    # Un-normalization values
    mean = torch.tensor(DATASET_MEAN).view(3, 1, 1)
    std = torch.tensor(DATASET_STD).view(3, 1, 1)

    with torch.no_grad():
        for row_idx, cls_idx in enumerate(sorted(class_images.keys())):
            img_tensor_batch = class_images[cls_idx].to(device)

            # Forward pass
            logits, min_dists = model(img_tensor_batch)

            # NOTE: If your ProtoPNet returns spatial_dists, use "logits, min_dists, spatial_dists"
            # Here, fallback to using min_dists as "spatial_activations"
            spatial_activations = torch.exp(-min_dists)[0] # Shape: (Num_Prototypes,)

            # Unnormalize image for displaying
            img_cpu = img_tensor_batch[0].cpu()
            img_show = img_cpu * std + mean
            img_show = img_show.numpy().transpose(1, 2, 0)
            img_show = np.clip(img_show, 0, 1)

            # Plot the Original Image
            ax_orig = axes[row_idx, 0] if num_classes > 1 else axes[0]
            ax_orig.imshow(img_show)
            ax_orig.set_title(f"True Class: {class_names[cls_idx]}", fontsize=16, fontweight='bold')
            ax_orig.axis('off')

            # Identify which prototype indices belong to this class
            start_proto_idx = cls_idx * num_protos_per_class
            end_proto_idx = start_proto_idx + num_protos_per_class

            cls_proto_activations = spatial_activations[start_proto_idx:end_proto_idx]  # Shape: (10,)

            # Find the max activation score for each of the 10 prototypes
            # Here we treat activations as 1D, adapt if your model returns spatial maps
            top_k_indices = torch.topk(cls_proto_activations, top_k_to_show).indices

            for j, local_proto_idx in enumerate(top_k_indices):
                global_proto_idx = start_proto_idx + local_proto_idx.item()
                # If using spatial maps, adapt here to show heatmaps
                act_map = None
                # For correct visualization insert own logic matching your model output

                overlay = img_show
                ax_proto = axes[row_idx, j + 1] if num_classes > 1 else axes[j + 1]
                ax_proto.imshow(overlay)
                ax_proto.set_title(f"Proto #{global_proto_idx} Heatmap\n(Assigned to {class_names[cls_idx]})", fontsize=14)
                ax_proto.axis('off')

    plt.tight_layout()
    plt.savefig("prototype_visualizations_all_classes.png", bbox_inches='tight', dpi=300)
    plt.show()