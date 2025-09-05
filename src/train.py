import torch
import torch.nn as nn
import torch.optim as optim
from src.dataset import get_cifar10_loaders
from src.model import get_model
from src.config import Config
import os
import matplotlib.pyplot as plt

def train():
    # Load data
    train_loader, val_loader, test_loader = get_cifar10_loaders()

    # Model, loss
    model = get_model("resnet18_pretrained").to(Config.device)
    criterion = nn.CrossEntropyLoss()

    # Initialize history dict for plotting
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    # --------- Phase 1: Train only classifier head ---------
    for name, param in model.named_parameters():
        if "fc" in name:   # last layer
            param.requires_grad = True
        else:
            param.requires_grad = False

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

    print("Phase 1: Training classifier head only...")
    best_val_acc = train_epochs(
        model, train_loader, val_loader, criterion, optimizer,
        num_epochs=5, history=history
    )

    # --------- Phase 2: Fine-tune last ResNet block + classifier ---------
    for name, param in model.named_parameters():
        if "layer4" in name or "fc" in name:   # unfreeze last block + classifier
            param.requires_grad = True
        else:
            param.requires_grad = False

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    print("Phase 2: Fine-tuning last block + classifier...")
    best_val_acc = train_epochs(
        model, train_loader, val_loader, criterion, optimizer,
        num_epochs=Config.epochs, start_best=best_val_acc, history=history
    )

    print("Training complete. Best Val Acc: {:.2f}%".format(best_val_acc))

    # 🔥 Plot training/validation curves
    plot_training_curves(history, phase1_epochs=5)


# ---------------- Helper function ----------------
def train_epochs(model, train_loader, val_loader, criterion, optimizer,
                 num_epochs=5, start_best=0.0, history=None):
    best_val_acc = start_best
    for epoch in range(num_epochs):
        # Training
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(Config.device), labels.to(Config.device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / total
        train_acc = 100. * correct / total

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(Config.device), labels.to(Config.device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= val_total
        val_acc = 100. * val_correct / val_total

        # ✅ Save metrics into history (for plotting)
        if history is not None:
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% "
              f"| Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(Config.save_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(Config.save_dir, "best_model.pth"))

    return best_val_acc


def plot_training_curves(history, phase1_epochs=5):
    plt.figure(figsize=(12, 5))

    # ---- Loss curves ----
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.axvline(x=phase1_epochs - 0.5, color="red", linestyle="--", alpha=0.7,
                label="Start Fine-Tuning")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training vs Validation Loss")

    # ---- Accuracy curves ----
    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.axvline(x=phase1_epochs - 0.5, color="red", linestyle="--", alpha=0.7)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.title("Training vs Validation Accuracy")

    plt.tight_layout()
    plt.savefig("results.png")
    print("Saved training curves to results.png")

