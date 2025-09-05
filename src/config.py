import torch

class Config:
    # Dataset
    batch_size = 128
    num_workers = 2
    val_ratio = 0.1

    # Model
    num_classes = 10

    # Training
    lr = 0.0001
    epochs = 20
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Checkpoints & logs
    save_dir = "experiments/checkpoints"