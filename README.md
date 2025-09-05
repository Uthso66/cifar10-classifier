# CIFAR-10 Image Classifier 🖼️🔍

A **PyTorch-based image classifier** trained on the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset using a **pretrained ResNet18** backbone.
The project demonstrates **transfer learning**, **fine-tuning**, and a reproducible training pipeline — perfect for showcasing ML engineering skills.

---

## 📊 Dataset

* **CIFAR-10** consists of:

  * **50,000 training images**
  * **10,000 test images**
  * **10 classes** (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)
* Images are **32x32 RGB**.
* We split training set into:

  * **45,000 for training**
  * **5,000 for validation**

---

## 🧠 Model

* **Architecture:** [ResNet18](https://arxiv.org/abs/1512.03385)
* **Initialization:** Pretrained on ImageNet (transfer learning)
* **Modifications:** Replaced final fully-connected layer with a new layer for 10 classes

---

## 🏋️ Training Procedure

Training is done in **two phases**:

1. **Phase 1 — Train classifier head only:**

   * Freeze all pretrained layers, train only the last fully-connected layer.
   * Acts as a warm-up to adapt the classifier to CIFAR-10 features.

2. **Phase 2 — Fine-tune last block + classifier:**

   * Unfreeze last ResNet block + classifier head.
   * Train with lower learning rate for better generalization.

📉 **Training curves** (loss & accuracy) are saved as `results.png`:

![Training Curves](results.png)

---

## ✅ Final Results

| Metric         | Accuracy   |
| -------------- | ---------- |
| **Validation** | **92.44%** |
| **Test**       | **92.39%** |

---

## 🚀 How to Run

### 1️⃣ Install dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2️⃣ Train the model

```bash
python scripts/train_baseline.py
```

This will:

* Train classifier head (Phase 1)
* Fine-tune last block (Phase 2)
* Save **best model weights** in `checkpoints/best_model.pth`
* Save **training curves** as `results.png`

### 3️⃣ Evaluate on test set

```bash
python scripts/evaluate.py
```

---

## 🗂 Project Structure

```
cifar10-classifier/
├── scripts/
│   ├── train_baseline.py
│   ├── evaluate.py
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── config.py
├── checkpoints/        # Saved models
├── results.png         # Training curves
└── README.md
```

---

## 🎯 Why This Project?

* Shows **practical ML pipeline skills**
* Demonstrates **transfer learning & fine-tuning**
* Easy to **reproduce** with a single command
* **Well-documented** for recruiters & collaborators