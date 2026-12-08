# CIFAR-10 Image Classification Using CNN

A modular PyTorch deep learning project for multi-class image classification on the CIFAR-10 dataset, featuring a custom Convolutional Neural Network (CNN) trained from scratch, reproducible preprocessing, early-stopping checkpointing, test-set evaluation, and publication-ready visualizations.

---

## 1. Project Overview

The objective of this project is to design, train, evaluate, and document a clean end-to-end image classification pipeline for categorizing 32x32 RGB images into 10 object classes using **PyTorch** and the **CIFAR-10** benchmark dataset.

Convolutional Neural Networks (CNNs) are well suited for image classification because convolutional filters learn local spatial hierarchies—progressing from edges and color textures in early layers to object parts in deeper layers—while weight sharing and spatial pooling keep parameter counts compact and provide translation invariance.

---

## 2. Key Features

- **Custom CNN built from scratch** using `torch.nn.Module` (`CIFAR10CNN`).
- **Three convolutional blocks** following a `3 -> 32 -> 64 -> 128` channel progression.
- **Batch normalization, ReLU activations, and max pooling** (`Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d`) in every convolutional block.
- **Dropout regularization** (`p=0.25`) in the fully connected classifier head.
- **Data augmentation** on the training split (`RandomCrop`, `RandomHorizontalFlip`, `RandomRotation`) with deterministic normalization on validation and test splits.
- **Deterministic train-validation split** (`45,000 / 5,000` using random seed `42`) with strict transform isolation and an untouched `10,000`-image official test set.
- **Early stopping** monitoring validation loss (`patience=5`) with a minimum `10`-epoch completion guarantee.
- **Best model checkpoint saving** to `models/best_cifar10_cnn.pth` whenever validation loss improves.
- **Comprehensive evaluation** generating `sklearn.metrics` classification reports and a confusion matrix heatmap.
- **Automated 300 DPI visualizations** of training loss, training accuracy, and class-wise F1 scores.

---

## 3. Dataset

The **CIFAR-10** dataset consists of **60,000 RGB color images** at **32x32** pixel resolution across **10 mutually exclusive classes** (6,000 images per class):

`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`

### Dataset Split

| Split | Samples | Batches (`batch_size=64`) | Shuffle | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| **Training** | 45,000 | 704 | Yes | Model parameter optimization |
| **Validation** | 5,000 | 79 | No | Hyperparameter/early-stopping monitoring |
| **Official Test** | 10,000 | 157 | No | Final unbiased evaluation only |

- **Official CIFAR-10 split**: 50,000 training images (`train=True`) and 10,000 test images (`train=False`).
- **Reproducible split**: `src/dataset.py` splits the 50,000 training images into 45,000 training and 5,000 validation images via `torch.utils.data.random_split` with `torch.Generator().manual_seed(42)`.
- **Separate transform wrappers**: `TransformedDataset` applies distinct preprocessing pipelines to training and validation subsets even though they originate from the same underlying CIFAR-10 training split.

### Preprocessing and Augmentation

- **Channel Normalization** (applied to all splits):
  - Mean: `(0.4914, 0.4822, 0.4465)`
  - Standard deviation: `(0.2470, 0.2435, 0.2616)`
- **Training transforms**:
  1. `transforms.RandomCrop(32, padding=4)`
  2. `transforms.RandomHorizontalFlip()`
  3. `transforms.RandomRotation(10)`
  4. `transforms.ToTensor()`
  5. `transforms.Normalize(mean, std)`
- **Validation and test transforms**:
  1. `transforms.ToTensor()`
  2. `transforms.Normalize(mean, std)` (no random augmentation)

---

## 4. CNN Architecture

The model (`CIFAR10CNN` in `src/model.py`) takes `(N, 3, 32, 32)` tensors and outputs `(N, 10)` raw logits (without `Softmax`, as expected by `nn.CrossEntropyLoss`).

```mermaid
flowchart LR
    in["Input (3 x 32 x 32)"] --> b1["Block 1: Conv2d 3->32, BN, ReLU, MaxPool (32 x 16 x 16)"]
    b1 --> b2["Block 2: Conv2d 32->64, BN, ReLU, MaxPool (64 x 8 x 8)"]
    b2 --> b3["Block 3: Conv2d 64->128, BN, ReLU, MaxPool (128 x 4 x 4)"]
    b3 --> flat["Flatten (2048)"]
    flat --> fc1["Dropout 0.25 -> Linear 2048->256 -> ReLU"]
    fc1 --> fc2["Dropout 0.25 -> Linear 256->10 (Raw Logits)"]
```

### Layer-by-Layer Summary

| Stage | Operations | Output Shape |
| :--- | :--- | :--- |
| Input | RGB image tensor | `(N, 3, 32, 32)` |
| Block 1 | `Conv2d(3, 32, k=3, p=1, bias=False)` -> `BatchNorm2d(32)` -> `ReLU` -> `MaxPool2d(2, 2)` | `(N, 32, 16, 16)` |
| Block 2 | `Conv2d(32, 64, k=3, p=1, bias=False)` -> `BatchNorm2d(64)` -> `ReLU` -> `MaxPool2d(2, 2)` | `(N, 64, 8, 8)` |
| Block 3 | `Conv2d(64, 128, k=3, p=1, bias=False)` -> `BatchNorm2d(128)` -> `ReLU` -> `MaxPool2d(2, 2)` | `(N, 128, 4, 4)` |
| Classifier | `Flatten()` -> `Dropout(0.25)` -> `Linear(2048, 256)` -> `ReLU` -> `Dropout(0.25)` -> `Linear(256, 10)` | `(N, 10)` |

- **Total trainable parameters**: `620,586`

---

## 5. Project Structure

```text
cnn-image-classification/
├── .venv/                             # Python 3.14.0 virtual environment (gitignored)
├── data/                              # CIFAR-10 archive and extracted batches (gitignored)
│   ├── cifar-10-batches-py/
│   └── cifar-10-python.tar.gz
├── models/                            # Saved model checkpoints (gitignored *.pth)
│   └── best_cifar10_cnn.pth
├── outputs/                           # Generated reports and figures (gitignored outputs/)
│   ├── figures/
│   │   ├── classwise_f1_score.png
│   │   ├── confusion_matrix.png
│   │   ├── training_accuracy.png
│   │   └── training_loss.png
│   └── reports/
│       ├── evaluation_report.json
│       └── training_history.json
├── src/                               # Modular Python source package
│   ├── __init__.py
│   ├── dataset.py                     # CIFAR-10 loading, transforms, splitting, DataLoaders
│   ├── model.py                       # CIFAR10CNN architecture and parameter/shape verification
│   ├── train.py                       # Training/validation loops, early stopping, checkpointing
│   ├── evaluate.py                    # Official test-set evaluation and confusion matrix plot
│   └── visualize.py                   # 300 DPI training/evaluation plots from JSON reports
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 6. Installation and Setup

### Prerequisites

- Windows (PowerShell)
- Python `3.14.0` (64-bit)

### 1. Create and Activate Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Upgrade `pip` and Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Dataset Download Behavior

Running any pipeline module that invokes dataset loading (`src.dataset`, `src.train`, or `src.evaluate`) calls `torchvision.datasets.CIFAR10(..., download=True)` targeting `data/`. Torchvision checks local archive/file integrity first and skips re-downloading when `data/cifar-10-batches-py/` is already present.

---

## 7. How to Run

Activate the virtual environment before running any module:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Inspect Dataset and DataLoaders

```powershell
python -m src.dataset
```
- **Expected output**: Downloads CIFAR-10 if missing, prints dataset sizes (`50,000` train / `10,000` test), sample labels, `45,000 / 5,000 / 10,000` split counts, and normalized tensor batch statistics (`(64, 3, 32, 32)` `torch.float32`).

### Verify CNN Architecture

```powershell
python -m src.model
```
- **Expected output**: Runs a dummy `(1, 3, 32, 32)` forward pass and confirms `(1, 10)` raw logit output and `620,586` trainable parameters.

### Train the Model

```powershell
python -m src.train
```
Supported CLI options (with defaults):
- `--epochs` (default: `20`) — Maximum training epochs
- `--min-epochs` (default: `10`) — Minimum epochs before early stopping can trigger
- `--patience` (default: `5`) — Validation-loss early stopping patience
- `--lr` (default: `0.001`) — Adam learning rate
- `--batch-size` (default: `64`) — Mini-batch size for train/validation DataLoaders
- `--seed` (default: `42`) — Random seed

Example with explicit arguments:

```powershell
python -m src.train --epochs 20 --min-epochs 10 --patience 5 --lr 0.001 --batch-size 64
```
- **Expected outputs**: Saves the best checkpoint to `models/best_cifar10_cnn.pth` and epoch-wise metrics to `outputs/reports/training_history.json`.

### Evaluate on the Official Test Set

```powershell
python -m src.evaluate
```
Supported CLI options (with defaults):
- `--checkpoint` (default: `models/best_cifar10_cnn.pth`) — Path to saved model checkpoint
- `--batch-size` (default: `64`) — Mini-batch size for test evaluation
- **Expected outputs**: Evaluates only the 10,000 official test images, prints the summary and `classification_report`, saves `outputs/reports/evaluation_report.json`, and exports `outputs/figures/confusion_matrix.png`.

### Generate Visualizations

```powershell
python -m src.visualize
```
Supported CLI options (with defaults):
- `--history` (default: `outputs/reports/training_history.json`) — Path to training history JSON
- `--evaluation` (default: `outputs/reports/evaluation_report.json`) — Path to evaluation report JSON
- **Expected outputs**: Saves 300 DPI PNG figures to `outputs/figures/training_loss.png`, `outputs/figures/training_accuracy.png`, and `outputs/figures/classwise_f1_score.png`.

---

## 8. Training Configuration and Results

The model was trained on **CPU** (`torch 2.15.0+cpu`, `num_workers=0`) using the configuration recorded in `outputs/reports/training_history.json`:

| Parameter | Value |
| :--- | :--- |
| Device | `cpu` |
| Epochs (Max / Completed) | `20` / `20` |
| Minimum Epochs Before Early Stopping | `10` |
| Early Stopping Patience | `5` (monitored `val_loss`) |
| Early Stopping Triggered | `False` |
| Batch Size | `64` |
| Optimizer | `Adam` |
| Learning Rate | `0.001` |
| Loss Function | `CrossEntropyLoss` |
| Random Seed | `42` |

### Training Summary (from `outputs/reports/training_history.json`)

- **Best Epoch**: `20`
- **Best Validation Accuracy**: `79.68%` (`0.7968`)
- **Best Validation Loss**: `0.5691` (`0.569132`)
- **Final Epoch (Epoch 20) Training Accuracy**: `75.74%` (`0.757378`)
- **Final Epoch (Epoch 20) Training Loss**: `0.6961` (`0.696120`)

*(Note: Training accuracy is slightly lower than validation accuracy because training samples undergo random crop, flip, and rotation augmentations plus dropout, while validation samples are evaluated deterministically without augmentation or dropout.)*

---

## 9. Test Evaluation Results

Evaluated on all **10,000** official CIFAR-10 test images using the Epoch 20 checkpoint (`outputs/reports/evaluation_report.json`):

| Metric | Value |
| :--- | :---: |
| **Test Accuracy** | **79.31%** (`0.7931`) |
| **Test Loss** | **0.585730** |
| **Macro Precision** | **0.7999** (`0.799928`) |
| **Macro Recall** | **0.7931** |
| **Macro F1-Score** | **0.7952** (`0.795212`) |
| **Weighted Precision** | **0.7999** |
| **Weighted Recall** | **0.7931** |
| **Weighted F1-Score** | **0.7952** |

### Class-wise Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `airplane` | 0.7959 | 0.8230 | 0.8092 | 1000 |
| `automobile` | 0.8999 | 0.9080 | 0.9039 | 1000 |
| `bird` | 0.6655 | 0.7540 | 0.7070 | 1000 |
| `cat` | 0.5979 | 0.6200 | 0.6087 | 1000 |
| `deer` | 0.7853 | 0.7570 | 0.7709 | 1000 |
| `dog` | 0.6741 | 0.7570 | 0.7131 | 1000 |
| `frog` | 0.8710 | 0.8100 | 0.8394 | 1000 |
| `horse` | 0.8949 | 0.7660 | 0.8254 | 1000 |
| `ship` | 0.9296 | 0.8720 | 0.8999 | 1000 |
| `truck` | 0.8852 | 0.8640 | 0.8745 | 1000 |

---

## 10. Visualizations

### Training and Validation Loss

![Training vs Validation Loss](outputs/figures/training_loss.png)

Tracks cross-entropy loss across all 20 epochs. Both training and validation loss decrease steadily, reaching the lowest validation loss (`0.5691`) at Epoch 20 without signs of overfitting.

### Training and Validation Accuracy

![Training vs Validation Accuracy](outputs/figures/training_accuracy.png)

Displays classification accuracy (%) per epoch. Validation accuracy climbs from `55.66%` at Epoch 1 to `79.68%` at the best checkpoint (Epoch 20), peaking at `79.76%` at Epoch 19.

### Class-wise F1 Scores

![Class-wise F1 Scores](outputs/figures/classwise_f1_score.png)

Compares per-class test F1 scores against the macro average (`0.7952`). Vehicle classes (`automobile`: `0.9039`, `ship`: `0.8999`, `truck`: `0.8745`) achieve the strongest scores, while fine-grained animal classes (`cat`: `0.6087`, `bird`: `0.7070`, `dog`: `0.7131`) are lower.

### Confusion Matrix

![Confusion Matrix](outputs/figures/confusion_matrix.png)

Shows true-versus-predicted sample counts across all 10,000 test images (rows = true class, columns = predicted class). The primary confusion pair is `cat` vs. `dog` (178 `cat` images predicted as `dog`, and 130 `dog` images predicted as `cat`), along with minor overlap between `automobile` and `truck`.

---

## 11. Model Checkpoint

- **Location**: `models/best_cifar10_cnn.pth`
- **Contents saved by `src/train.py`**:
  - `epoch`: Epoch index of the best validation loss (`20`)
  - `model_state_dict`: Trained weights and buffers for `CIFAR10CNN`
  - `optimizer_state_dict`: `Adam` optimizer state
  - `train_loss`, `train_acc`, `val_loss`, `val_acc`: Metrics recorded at the best epoch
  - `num_classes` (`10`) and `class_names` (tuple of the 10 CIFAR-10 labels)
  - `config`: Serialized `TrainConfig` dictionary
- **Version Control Note**: `.gitignore` excludes `*.pth`, `data/`, `.venv/`, and `outputs/` by default so large binary weights, downloaded datasets, and generated artifacts are not committed to Git. To distribute a trained checkpoint or showcase figures on GitHub, share `.pth` weights via GitHub Releases or Git LFS, and explicitly force-add or unignore `outputs/figures/*.png` if desired.

---

## 12. Limitations and Future Improvements

### Current Limitations (Implemented Baseline)

- **Shallow 3-block architecture**: With 3 convolutional layers (`620,586` parameters), capacity is limited on visually similar animal classes such as `cat` and `dog`.
- **Constant learning rate**: `Adam` uses a fixed `0.001` learning rate throughout all 20 epochs without decay.
- **CPU execution**: Training and evaluation ran on CPU (`torch 2.15.0+cpu`), limiting practical epoch budgets and batch throughput.

### Planned / Future Improvements (Not Yet Implemented)

- **Deeper CNN backbones**: Add double-conv VGG-style blocks or residual skip connections (`ResNet`-style blocks) to improve feature extraction.
- **Learning-rate scheduling**: Add `CosineAnnealingLR` or `ReduceLROnPlateau` to refine convergence in later epochs.
- **Stronger regularization and augmentation**: Explore `ColorJitter`, `RandomErasing` (Cutout), or label smoothing.
- **Hyperparameter tuning and GPU acceleration**: Run systematic sweeps over dropout, weight decay, and batch size with CUDA-enabled PyTorch when an NVIDIA GPU is available.

---

## 13. Conclusion

This project implements a complete, modular PyTorch workflow for CIFAR-10 image classification—from deterministic data preparation and custom CNN modeling to CPU-compatible training, test-set evaluation, and visual diagnostics. Across 20 epochs, the 3-block `CIFAR10CNN` (`620,586` trainable parameters) achieved **79.68%** validation accuracy (`0.5691` validation loss) and generalized closely to the untouched 10,000-image CIFAR-10 test set with **79.31%** test accuracy, **0.585730** test loss, and **0.7952** macro F1-score.

---

## 14. Author and Technologies

- **Author**: *Prince Maurya (GitHub/contact details can be updated here)*
- **Technologies Used**:
  - Python `3.14.0`
  - PyTorch (`2.15.0+cpu`) & Torchvision (`0.29.2+cpu`)
  - NumPy (`2.5.5`) & Pandas (`3.1.2`)
  - scikit-learn (`1.9.1`)
  - Matplotlib (`3.11.2`) & Seaborn (`0.13.2`)
  - tqdm (`4.70.1`) & Pillow (`13.0.0`)
