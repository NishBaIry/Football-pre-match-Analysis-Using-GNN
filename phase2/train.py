"""
Run from project root: python phase2/train.py
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from sklearn.metrics import f1_score

from dataset import TacticalDataset
from label_utils import compute_class_weights
from model import TacticalGNN

PROCESSED_DIR = "./phase2/processed"
CHECKPOINT_DIR = "./phase2/checkpoints"
BATCH_SIZE = 32
LR = 0.01
EPOCHS = 100
PATIENCE = 10
NUM_CLASSES = 3
SEED = int(os.environ.get("SEED", "123"))  # pinned for reproducible runs (re-picked after adding avg_pass_length feature)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_labels(dataset) -> list:
    return [int(dataset.get(i).y.item()) for i in range(len(dataset))]


def accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    return (preds == targets).float().mean().item()


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch, batch.edge_attr.squeeze(-1))
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        preds = out.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(batch.y.cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    return total_loss / len(loader.dataset), accuracy(all_preds, all_targets)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []

    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.batch, batch.edge_attr.squeeze(-1))
        preds = out.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(batch.y.cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    acc = accuracy(all_preds, all_targets)
    f1 = f1_score(all_targets.numpy(), all_preds.numpy(), average=None, labels=[0, 1, 2], zero_division=0)
    macro_f1 = float(f1.mean())
    return acc, f1, macro_f1


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | seed: {SEED}")

    print("Loading datasets...")
    train_ds = TacticalDataset(os.path.join(PROCESSED_DIR, "graphs_train.pkl"))
    val_ds = TacticalDataset(os.path.join(PROCESSED_DIR, "graphs_val.pkl"))
    test_ds = TacticalDataset(os.path.join(PROCESSED_DIR, "graphs_test.pkl"))
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    train_labels = get_labels(train_ds)
    class_weights = compute_class_weights(train_labels).to(device)
    print(f"  Class weights (HP / DC / LB): {class_weights.tolist()}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = TacticalGNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    best_val_f1 = 0.0
    patience_counter = 0
    best_epoch = 0

    print("\nEpoch | Train Loss | Train Acc | Val Acc | Val MacroF1")
    print("-" * 57)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_acc, _, val_f1 = evaluate(model, val_loader, device)

        print(f"  {epoch:3d}  |  {train_loss:.4f}    |  {train_acc:.4f}   |  {val_acc:.4f}  |  {val_f1:.4f}")

        # Select on macro-F1, not accuracy: accuracy on an imbalanced val set rewards
        # ignoring the minority (Defensive) class; macro-F1 weights all three equally.
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "best_model.pt"))
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\nEarly stopping at epoch {epoch} (best val macro-F1 {best_val_f1:.4f} at epoch {best_epoch})")
                break

    print(f"\nBest val macro-F1: {best_val_f1:.4f} (epoch {best_epoch})")

    print("\nEvaluating on test set...")
    model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, "best_model.pt"), map_location=device))
    test_acc, f1, test_macro_f1 = evaluate(model, test_loader, device)
    print(f"Test accuracy: {test_acc:.4f} | macro-F1: {test_macro_f1:.4f}")
    print(f"Per-class F1  —  Possession: {f1[0]:.3f} | Counter: {f1[1]:.3f} | Defensive: {f1[2]:.3f}")


if __name__ == "__main__":
    main()
