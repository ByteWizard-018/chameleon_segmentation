"""
train_cnn_v2.py
===============
Train the paper's 1-D Residual CNN on the Chameleon BASE dataset.

KEY FIXES over the ChatGPT version
------------------------------------
1. Paper architecture: ConvBlock → ResBlock(16) → ResBlock(32) → GAP → FC
   (kernel=64, no MaxPool, GlobalAveragePool instead)
2. Train/test split is BY TRACE (separate .npy files), not by windows.
3. Adam + OneCycleLR scheduler (paper §4.2).
4. Weighted CrossEntropyLoss for class imbalance.
5. Saves best model checkpoint.
6. Reports per-class accuracy + confusion matrix.

Usage
-----
python train_cnn_v2.py
python train_cnn_v2.py --epochs 30 --batch-size 128
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────
#  Model  (matches paper §4 architecture)
# ─────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Conv1d → BatchNorm → ReLU  (paper building block)."""
    def __init__(self, in_ch, out_ch, kernel=64, dropout=0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel,
                      padding='same', bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    """Two ConvBlocks with a skip connection  (paper §4)."""
    def __init__(self, in_ch, out_ch, kernel=64, dropout=0.30):
        super().__init__()
        self.c1 = ConvBlock(in_ch,  out_ch, kernel, dropout)
        self.c2 = ConvBlock(out_ch, out_ch, kernel, dropout=0.0)
        self.skip = (nn.Sequential(
                         nn.Conv1d(in_ch, out_ch, 1, bias=False),
                         nn.BatchNorm1d(out_ch))
                     if in_ch != out_ch else nn.Identity())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.c2(self.c1(x)) + self.skip(x))


class ChameleonCNN(nn.Module):
    """
    Paper architecture (§4):
      ConvBlock(1→16) → ResBlock(16→16) → ResBlock(16→32)
      → GlobalAvgPool → Linear(32→128) → ReLU → Linear(128→3)
    """
    def __init__(self, num_classes=3, dropout=0.30):
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBlock(1,  16, kernel=64, dropout=dropout),  # initial block
            ResBlock (16, 16, kernel=64, dropout=dropout),  # res block 1
            ResBlock (16, 32, kernel=64, dropout=dropout),  # res block 2
        )
        self.gap = nn.AdaptiveAvgPool1d(1)   # global average pool
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.gap(self.backbone(x)))

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────
#  Training helpers
# ─────────────────────────────────────────────────────────────

def load_data(train_X_path, train_y_path, test_X_path, test_y_path,
              val_frac=0.10, batch_size=128, seed=42):
    """Load pre-built .npy files and return DataLoaders."""
    X_tr = torch.tensor(np.load(train_X_path)).unsqueeze(1)  # (N,1,W)
    y_tr = torch.tensor(np.load(train_y_path)).long()
    X_te = torch.tensor(np.load(test_X_path)).unsqueeze(1)
    y_te = torch.tensor(np.load(test_y_path)).long()

    full_train = TensorDataset(X_tr, y_tr)
    n_val  = max(1, int(len(full_train) * val_frac))
    n_tr   = len(full_train) - n_val
    train_ds, val_ds = random_split(
        full_train, [n_tr, n_val],
        generator=torch.Generator().manual_seed(seed))

    test_ds = TensorDataset(X_te, y_te)

    def loader(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size,
                          shuffle=shuffle, num_workers=0)

    return (loader(train_ds, True),
            loader(val_ds,   False),
            loader(test_ds,  False))


def class_weights_from_labels(y: np.ndarray, n_classes=3):
    """Inverse-frequency weights for CrossEntropyLoss."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w)


def run_epoch(model, loader, criterion, optimizer, scheduler, device, train):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss   = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * y.size(0)
            correct    += (logits.argmax(1) == y).sum().item()
            n          += y.size(0)
    return total_loss / n, correct / n


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--train-X', default='X_train.npy')
    p.add_argument('--train-y', default='y_train.npy')
    p.add_argument('--test-X',  default='X_test.npy')
    p.add_argument('--test-y',  default='y_test.npy')
    p.add_argument('--epochs',      type=int,   default=30)
    p.add_argument('--batch-size',  type=int,   default=128)
    p.add_argument('--lr',          type=float, default=0.007)
    p.add_argument('--dropout',     type=float, default=0.30)
    p.add_argument('--device',      default='cuda' if torch.cuda.is_available()
                                             else 'cpu')
    p.add_argument('--checkpoint',  default='best_model.pth')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"Device: {device}")

    # ── Data ────────────────────────────────────────────────────────────
    print("Loading data …")
    train_loader, val_loader, test_loader = load_data(
        args.train_X, args.train_y,
        args.test_X,  args.test_y,
        batch_size=args.batch_size,
    )
    y_train = np.load(args.train_y)
    cw = class_weights_from_labels(y_train).to(device)
    print(f"  Train={len(train_loader.dataset)}  "
          f"Val={len(val_loader.dataset)}  "
          f"Test={len(test_loader.dataset)}")
    print(f"  Class weights: {cw.cpu().numpy().round(3)}")

    # ── Model ────────────────────────────────────────────────────────────
    model = ChameleonCNN(num_classes=3, dropout=args.dropout).to(device)
    print(f"Model parameters: {model.n_params():,}")

    criterion = nn.CrossEntropyLoss(weight=cw)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=3e-5)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr,
        epochs=args.epochs, steps_per_epoch=len(train_loader),
        pct_start=0.3, anneal_strategy='cos',
    )

    # ── Training loop ────────────────────────────────────────────────────
    history = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[])
    best_val_acc = 0.0

    print(f"\nTraining for {args.epochs} epochs …")
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion,
                                    optimizer, scheduler, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader,   criterion,
                                    optimizer, scheduler, device, train=False)

        history['train_loss'].append(tr_loss)
        history['val_loss'  ].append(va_loss)
        history['train_acc' ].append(tr_acc)
        history['val_acc'   ].append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), args.checkpoint)

        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"  Epoch {epoch:3d}/{args.epochs} | "
                  f"tr_loss={tr_loss:.4f}  tr_acc={tr_acc*100:.1f}% | "
                  f"val_loss={va_loss:.4f}  val_acc={va_acc*100:.1f}%")

    print(f"\nBest val accuracy: {best_val_acc*100:.2f}%")
    print(f"Checkpoint saved → {args.checkpoint}")

    # ── Test evaluation ──────────────────────────────────────────────────
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            preds = model(x.to(device)).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    test_acc   = (all_preds == all_labels).mean()

    print(f"\n── Test Set Results (UNSEEN TRACES) ──────────────────────")
    print(f"  Overall accuracy: {test_acc*100:.2f}%")

    # Per-class breakdown
    label_names = {0: 'Noise', 1: 'AES Start', 2: 'AES Middle'}
    for c in range(3):
        mask   = all_labels == c
        if mask.sum() == 0:
            continue
        c_acc  = (all_preds[mask] == c).mean()
        print(f"  Class {c} ({label_names[c]}): "
              f"{mask.sum()} samples, accuracy={c_acc*100:.1f}%")

    # ── Plots ────────────────────────────────────────────────────────────

    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'],   label='Val')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss (train vs val)')
    axes[0].legend()

    axes[1].plot([a*100 for a in history['train_acc']], label='Train')
    axes[1].plot([a*100 for a in history['val_acc']],   label='Val')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Accuracy (train vs val)')
    axes[1].legend()

    fig.suptitle('ChameleonCNN Training – BASE subdataset', fontsize=12)
    plt.tight_layout()
    plt.savefig('training_curves_v2.png', dpi=150)
    print("\nSaved training_curves_v2.png")

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['Noise', 'AES Start', 'AES Middle'])
    disp.plot(cmap='Blues')
    plt.title(f'Confusion Matrix – Test Traces\nAccuracy: {test_acc*100:.1f}%')
    plt.tight_layout()
    plt.savefig('confusion_matrix_v2.png', dpi=150)
    print("Saved confusion_matrix_v2.png")

    print("\n⚠️  If test accuracy is still very high (>95%) that's EXPECTED")
    print("   on BASE (unprotected). DFS/RD/MRP/CHF will be harder.")
    print("   The REAL evaluation is the segmentation IoU — run evaluate_v2.py next.")


if __name__ == '__main__':
    main()