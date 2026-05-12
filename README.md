# EO-SAR Binary Change Detection

## Overview

This project performs binary change detection on EO-SAR satellite imagery using a U-Net segmentation model.

The task involves detecting damaged or destroyed regions between pre-event and post-event satellite images.

---

# Architecture

- U-Net
- Encoder: MobileNetV2
- Framework: PyTorch
- Loss: BCE + Dice Loss

---

# Dataset

Dataset contains:
- Pre-event images
- Post-event images
- Binary masks

---

# Training Configuration

| Parameter | Value |
|---|---|
| Image Size | 128x128 |
| Batch Size | 1 |
| Epochs | 15 |
| Optimizer | AdamW |
| Learning Rate | 1e-4 |

---

# Results

| Metric | Score |
|---|---|
| Precision | 0.7519 |
| Recall | 0.5730 |
| F1 Score | 0.6503 |
| IoU | 0.4818 |

---

# Confusion Matrix

TN: 4406495  
FP: 169478  
FN: 382753 
TP: 513530  

---

# Observations

- The lightweight MobileNetV2 encoder provided stable training.
- Data augmentation improved generalization.
- Overfitting was observed after extended training.

---

# Future Work

- Transformer-based segmentation
- Multi-scale feature fusion
- Advanced SAR preprocessing
- Attention-based architectures

---

# Model Weights

https://drive.google.com/file/d/1LU3NMNmFQjP-AGWUWWUpJDxChRt24_0u/view?usp=sharing

---

# Installation

```bash
pip install -r requirements.txt
```

---

# Training

```bash
python train.py
```

---

# Evaluation

```bash
python evaluate.py
```