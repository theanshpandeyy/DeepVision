# CIFAR-10 Object Recognition with a Custom CNN

An end-to-end deep learning implementation built with PyTorch to classify images from the CIFAR-10 dataset. The project includes a custom CNN architecture, data preprocessing, augmentation, model training, validation-based checkpoint selection, performance evaluation, and visual analysis.

---

## 1. About the Project

This project focuses on developing an image classification model capable of identifying 10 different object categories from small RGB images.

The CIFAR-10 dataset is used to train and evaluate a convolutional neural network (CNN). The model learns visual patterns through convolutional layers, batch normalization, activation functions, and pooling operations.

The complete workflow is organized into separate Python modules to make the implementation easier to maintain, execute, and reproduce.

## 2. Implementation Highlights

- Developed a custom CNN using PyTorch's `nn.Module`.
- Implemented three convolutional stages with channel sizes of 32, 64, and 128.
- Applied batch normalization and ReLU after convolution operations.
- Used max pooling to progressively reduce spatial dimensions.
- Added dropout layers to control overfitting.
- Applied random cropping, horizontal flipping, and rotation during training.
- Used a fixed random seed for reproducible dataset splitting.
- Implemented early stopping based on validation loss.
- Saved the best-performing model checkpoint.
- Generated classification reports, confusion matrices, and training graphs.

## 3. Dataset Information

The CIFAR-10 benchmark contains 60,000 color images, each measuring 32 × 32 pixels. The images belong to 10 categories:

`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`.

### Data Distribution

| Dataset | Images | Batches (64) | Role |
|---|---:|---:|---|
| Training | 45,000 | 704 | Learning model parameters |
| Validation | 5,000 | 79 | Monitoring model performance |
| Testing | 10,000 | 157 | Final model assessment |

The original training partition of 50,000 images is divided into training and validation subsets using `random_split` with seed `42`. The official 10,000-image test partition remains separate.

### Data Preparation

All images undergo tensor conversion and channel-wise normalization.

**Normalization values:**
- Mean: `(0.4914, 0.4822, 0.4465)`
- Standard deviation: `(0.2470, 0.2435, 0.2616)`

Training augmentation includes:
1. Random cropping with padding of 4 pixels.
2. Random horizontal flipping.
3. Random rotation up to 10 degrees.
4. Tensor conversion and normalization.

Validation and test images use deterministic preprocessing without random augmentation.

## 4. Network Design

The classification model is implemented in `src/model.py` under the name `CIFAR10CNN`.

It accepts an input tensor of shape `(N, 3, 32, 32)` and produces 10 output logits corresponding to the CIFAR-10 classes.

### Network Flow

```text
Input Image: 3 × 32 × 32
        |
Conv Block 1: 3 → 32
BatchNorm + ReLU + MaxPool
        |
Output: 32 × 16 × 16
        |
Conv Block 2: 32 → 64
BatchNorm + ReLU + MaxPool
        |
Output: 64 × 8 × 8
        |
Conv Block 3: 64 → 128
BatchNorm + ReLU + MaxPool
        |
Output: 128 × 4 × 4
        |
Flatten: 2048 Features
        |
Dropout (0.25)
        |
Linear: 2048 → 256
        |
ReLU + Dropout (0.25)
        |
Linear: 256 → 10
        |
Class Predictions
```

### Architecture Summary

| Component | Configuration |
|---|---|
| Input | 3-channel RGB image |
| Convolution blocks | 3 |
| Channel progression | 32 → 64 → 128 |
| Kernel size | 3 × 3 |
| Pooling | 2 × 2 MaxPool |
| Hidden classifier layer | 256 neurons |
| Dropout probability | 0.25 |
| Output classes | 10 |
| Trainable parameters | 620,586 |

The final layer returns raw logits, which are passed directly to `CrossEntropyLoss`.

## 5. Repository Layout

```text
cnn-image-classification/
│
├── data/
│   └── CIFAR-10 dataset files
│
├── models/
│   └── best_cifar10_cnn.pth
│
├── outputs/
│   ├── figures/
│   │   ├── classwise_f1_score.png
│   │   ├── confusion_matrix.png
│   │   ├── training_accuracy.png
│   │   └── training_loss.png
│   │
│   └── reports/
│       ├── evaluation_report.json
│       └── training_history.json
│
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 6. Environment Setup

### Requirements

- Windows operating system
- Python 3.14.0 (64-bit)
- PowerShell

### Create Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The CIFAR-10 dataset is downloaded automatically into the `data/` directory when the dataset-loading pipeline is executed, provided it is not already available locally.

## 7. Executing the Pipeline

Run the following modules from the project's root directory.

### Dataset Preparation

```powershell
python -m src.dataset
```

Loads the dataset, prepares the data subsets, applies transformations, and displays dataset and batch information.

### Architecture Verification

```powershell
python -m src.model
```

Checks the CNN using a sample input and verifies the output dimensions and trainable parameter count.

### Model Training

```powershell
python -m src.train
```

The training module supports these configuration parameters:

| Argument | Default | Description |
|---|---:|---|
| `--epochs` | 20 | Maximum training epochs |
| `--min-epochs` | 10 | Minimum training duration |
| `--patience` | 5 | Early stopping patience |
| `--lr` | 0.001 | Learning rate |
| `--batch-size` | 64 | Batch size |
| `--seed` | 42 | Random seed |

Example:

```powershell
python -m src.train --epochs 20 --min-epochs 10 --patience 5 --lr 0.001 --batch-size 64
```

The training process stores the best checkpoint in `models/best_cifar10_cnn.pth` and records epoch-level metrics in `outputs/reports/training_history.json`.

### Model Evaluation

```powershell
python -m src.evaluate
```

Evaluates the saved checkpoint against the official test dataset and generates:
- Classification metrics.
- A detailed class-wise report.
- A confusion matrix.
- `evaluation_report.json`.

### Visualization Generation

```powershell
python -m src.visualize
```

Creates high-resolution plots for training loss, accuracy, and class-wise F1 scores. Figures are exported at 300 DPI.

## 8. Training Configuration

The model was trained using CPU execution with the following settings:

| Parameter | Configuration |
|---|---|
| Device | CPU |
| PyTorch | 2.15.0+cpu |
| Epochs completed | 20 |
| Batch size | 64 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Early stopping patience | 5 |
| Random seed | 42 |
| Early stopping triggered | No |

### Validation Performance

| Metric | Result |
|---|---:|
| Best epoch | 20 |
| Validation accuracy | 79.68% |
| Validation loss | 0.5691 |
| Final training accuracy | 75.74% |
| Final training loss | 0.6961 |

Training accuracy is lower than validation accuracy in this run because training uses random augmentation and dropout, whereas validation uses deterministic preprocessing and evaluation mode.

## 9. Test Dataset Results

The final checkpoint was evaluated on the complete official test set containing 10,000 images.

| Evaluation Metric | Score |
|---|---:|
| Test accuracy | **79.31%** |
| Test loss | 0.585730 |
| Macro precision | 0.7999 |
| Macro recall | 0.7931 |
| Macro F1-score | **0.7952** |
| Weighted precision | 0.7999 |
| Weighted recall | 0.7931 |
| Weighted F1-score | 0.7952 |

### Class-wise Performance

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Airplane | 0.7959 | 0.8230 | 0.8092 |
| Automobile | 0.8999 | 0.9080 | 0.9039 |
| Bird | 0.6655 | 0.7540 | 0.7070 |
| Cat | 0.5979 | 0.6200 | 0.6087 |
| Deer | 0.7853 | 0.7570 | 0.7709 |
| Dog | 0.6741 | 0.7570 | 0.7131 |
| Frog | 0.8710 | 0.8100 | 0.8394 |
| Horse | 0.8949 | 0.7660 | 0.8254 |
| Ship | 0.9296 | 0.8720 | 0.8999 |
| Truck | 0.8852 | 0.8640 | 0.8745 |

## 10. Performance Visuals

The project generates four visual outputs for inspecting model behavior.

**Training and Validation Loss**

`outputs/figures/training_loss.png`

Displays the loss progression across training epochs and helps assess convergence.

**Training and Validation Accuracy**

`outputs/figures/training_accuracy.png`

Shows how classification accuracy changes during model optimization.

**Class-wise F1 Analysis**

`outputs/figures/classwise_f1_score.png`

Compares individual class F1 scores with the overall macro F1-score of 0.7952.

**Confusion Matrix**

`outputs/figures/confusion_matrix.png`

Illustrates correct and incorrect predictions across the 10 object categories. The most noticeable confusion occurs between cats and dogs.

## 11. Model Storage

The selected model is stored at:

```text
models/best_cifar10_cnn.pth
```

The checkpoint contains:
- Trained model parameters and buffers.
- Optimizer state.
- Best epoch information.
- Training and validation metrics.
- Class labels and model configuration.

The `.gitignore` configuration excludes downloaded datasets, virtual environments, generated outputs, and `.pth` checkpoint files to avoid committing large artifacts unnecessarily.

## 12. Known Limitations and Possible Extensions

### Current Limitations

- The network uses a relatively compact three-block CNN architecture.
- The learning rate remains fixed throughout training.
- Training and evaluation were performed on CPU.
- Visually similar categories, especially cats and dogs, remain more difficult to distinguish.

### Future Development

- Experiment with deeper CNN architectures and residual connections.
- Introduce learning-rate scheduling.
- Explore additional image augmentation techniques.
- Tune dropout, weight decay, and batch size.
- Evaluate GPU-based training when compatible CUDA hardware is available.

These improvements are potential extensions and are not part of the current implementation.

## 13. Final Summary

This implementation demonstrates a modular image classification workflow using PyTorch and CIFAR-10. It covers dataset preparation, augmentation, CNN development, model optimization, checkpoint management, and independent test evaluation.

After 20 training epochs, the model achieved **79.68% validation accuracy** and **79.31% test accuracy**, with a macro F1-score of **0.7952** on the official test dataset.

## 14. Author and Technology Stack

**Author:** Ansh Pandey

**Technologies:**
- Python 3.14.0
- PyTorch 2.15.0+cpu
- Torchvision 0.29.2+cpu
- NumPy 2.5.5
- Pandas 3.1.2
- Scikit-learn 1.9.1
- Matplotlib 3.11.2
- Seaborn 0.13.2
- tqdm 4.70.1
- Pillow 13.0.0
