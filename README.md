# Sensitivity-Aware Adaptive Privacy-Preserving Federated Learning for Smart Healthcare Systems

## 1. Project Overview

Federated Learning (FL) enables multiple healthcare institutions to collaboratively train machine learning models without sharing their raw patient data.

However, shared model updates may reveal sensitive information about patients. Different healthcare institutions may also require different levels of privacy protection.

This project proposes a sensitivity-aware federated learning framework that assigns client-specific privacy budgets using differential privacy and reduces communication overhead through Top-k gradient sparsification.

Preliminary experiments are conducted using the PneumoniaMNIST dataset across five non-IID healthcare clients.

> Research scope: Adaptive differential privacy and Top-k sparsification are proposed components that require further implementation and evaluation.

## 2. Project Objectives

- Implement federated learning for medical image classification.
- Keep medical images within their respective healthcare clients.
- Assign sensitivity scores to individual clients.
- Allocate adaptive privacy budgets based on client sensitivity.
- Apply differential privacy using DP-SGD.
- Reduce communication overhead using Top-k sparsification.
- Aggregate local models using Weighted FedAvg.
- Evaluate classification performance using accuracy and macro F1-score.

## 3. System Workflow

The proposed framework follows these stages:

1. Initialize the global CNN model.
2. Distribute the global model to five healthcare clients.
3. Train the model locally on each client's medical images.
4. Assign client-specific sensitivity scores.
5. Calculate adaptive privacy budgets.
6. Apply gradient clipping and noise addition using DP-SGD.
7. Apply Top-k gradient sparsification.
8. Send processed model updates to the central server.
9. Aggregate updates using Weighted FedAvg.
10. Repeat the process for subsequent training rounds.

### System Architecture

<p align="center">
  <img src="img/architecture.png" width="100%">
</p>

<p align="center">
  <b>Figure 1: Proposed Sensitivity-Aware Adaptive Privacy-Preserving Federated Learning Architecture</b>
</p>

## 4. Dataset Description

Dataset: PneumoniaMNIST

The project uses PneumoniaMNIST from the MedMNIST v2 collection for binary chest X-ray classification.

### Dataset Statistics

| Parameter | Value |
|---|---|
| Total Images | 5,856 |
| Training Images | 4,708 |
| Validation Images | 524 |
| Testing Images | 624 |
| Image Resolution | 224 × 224 |
| Number of Classes | 2 |
| Number of Clients | 5 |
| Distribution | Non-IID |
| Dirichlet Parameter | 0.5 |

### Sample Chest X-ray Images

<p align="center">
  <img src="img/chest_xrays.png" width="85%">
</p>

<p align="center">
  <b>Figure 2: Sample Normal and Pneumonia Chest X-ray Images</b>
</p>

### Non-IID Client Distribution

The training dataset is distributed among five clients using a Dirichlet distribution with α = 0.5.

| Client | Normal | Pneumonia | Total |
|---|---:|---:|---:|
| Client 1 | 97 | 1311 | 1408 |
| Client 2 | 565 | 353 | 918 |
| Client 3 | 386 | 166 | 552 |
| Client 4 | 109 | 1024 | 1133 |
| Client 5 | 57 | 640 | 697 |
| Total | 1214 | 3494 | 4708 |

<p align="center">
  <img src="img/client_distribution.png" width="85%">
</p>

<p align="center">
  <b>Figure 3: Non-IID Data Distribution Across Five Healthcare Clients</b>
</p>

Dataset source: [MedMNIST](https://medmnist.com/)

## 5. Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Development Environment | Google Colab |
| Deep Learning Framework | PyTorch |
| Privacy Framework | Opacus (Proposed) |
| Numerical Processing | NumPy |
| Data Handling | Pandas |
| Visualization | Matplotlib |
| Model | CNN |
| Federated Algorithm | FedAvg |
| Dataset | PneumoniaMNIST |
| Version Control | Git and GitHub |

## 6. Proposed Methodology

### 6.1 Local Healthcare Clients

Each healthcare client maintains its own local medical image dataset and trains a CNN model without transferring raw images to the central server.

### 6.2 Client Sensitivity Score

Each client is assigned a sensitivity score between 0 and 1.

- Higher sensitivity requires greater privacy protection.
- Lower sensitivity requires comparatively less privacy protection.

The sensitivity score is assigned according to the system's privacy policy.

### 6.3 Adaptive Privacy Budget

The privacy budget for each client is calculated using:

```math
\epsilon_k = \epsilon_{\max} - s_k(\epsilon_{\max}-\epsilon_{\min})
```

Where:

- εk: Privacy budget of client k.
- sk: Client sensitivity score.
- εmax: Maximum privacy budget.
- εmin: Minimum privacy budget.

Higher sensitivity results in a smaller privacy budget.

### 6.4 Differentially Private Local Training

DP-SGD is proposed to protect sensitive training information through:

- Per-example gradient calculation.
- Gradient clipping.
- Calibrated noise addition.
- Cumulative privacy loss accounting.

### 6.5 Top-k Gradient Sparsification

Top-k sparsification retains only the largest-magnitude components of the private model update.

This is intended to reduce the amount of information transmitted to the central server.

### 6.6 Weighted Federated Averaging

The central server combines local model updates using Weighted FedAvg.

Each client's contribution is weighted according to its number of training samples.

## 7. Experimental Results

### 7.1 Federated Training Performance

The client-weighted Poisson-sampling experiment was conducted over five federated learning rounds.

<p align="center">
  <img src="img/training_performance.png" width="85%">
</p>

<p align="center">
  <b>Figure 4: Validation Accuracy and Macro F1-score Across Five Federated Learning Rounds</b>
</p>

- Initial validation accuracy: 71.37%
- Final validation accuracy: 65.27%
- Initial macro F1-score: 50.13%
- Final macro F1-score: 60.62%

### 7.2 Confusion Matrix

<p align="center">
  <img src="img/confusion_matrix.png" width="75%">
</p>

<p align="center">
  <b>Figure 5: Validation Confusion Matrix</b>
</p>

The model correctly classified 81 normal images and 261 pneumonia images in the final client-weighted Poisson-sampling round.

### 7.3 Model Performance Comparison

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Majority-Class Predictor | 74.24% | 42.61% |
| Standard FedAvg | 74.24% | 42.61% |
| Class-Balanced FedAvg | 65.65% | 62.21% |
| Poisson-Sampled FedAvg | 70.04% | 47.58% |
| Client-Weighted Poisson FedAvg | 65.27% | 60.62% |
| Centralized Diagnostic | 72.71% | 63.89% |

<p align="center">
  <img src="img/model_comparison.png" width="90%">
</p>

<p align="center">
  <b>Figure 6: Preliminary Model Performance Comparison</b>
</p>

These preliminary experiments use different training configurations and should not be interpreted as a controlled comparison.

## 8. Repository Structure

```text
Sensitivity-Aware-Privacy-Preserving-Federated-Learning/
│
├── code/
│
├── img/
│   ├── architecture.png
│   ├── chest_xrays.png
│   ├── client_distribution.png
│   ├── training_performance.png
│   ├── confusion_matrix.png
│   └── model_comparison.png
│
├── LICENSE
└── README.md
```

## 9. Limitations

- Healthcare clients are simulated using a single benchmark dataset.
- Actual hospital data has not been used.
- Adaptive differential privacy has not yet been implemented.
- Top-k sparsification has not yet been implemented.
- No formal differential privacy guarantee is currently provided.
- Preliminary results are based on validation data.

## 10. Future Work

- Implement adaptive privacy budget allocation.
- Integrate DP-SGD using Opacus.
- Implement cumulative privacy loss accounting.
- Apply Top-k gradient sparsification.
- Evaluate privacy and classification performance.
- Measure communication and computational costs.
- Validate the framework using additional healthcare datasets.

## 11. Team Details

Project Title: Sensitivity-Aware Adaptive Privacy-Preserving Federated Learning for Smart Healthcare Systems

Institution: Saveetha Engineering College, Chennai

### Team Members

| Name | Department |
|---|---|
| Kolli Amos Daniel | Artificial Intelligence and Machine Learning |
| D. Bala Subramanyam | Computer Science and Engineering |
| K. Hemanth Yadav | Cyber Security |
| M. V. Vamsidhar Reddy | Computer Science and Engineering |

## 12. References

1. B. McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data," 2017.

2. P. Kairouz et al., "Advances and Open Problems in Federated Learning," 2021.

3. L. Zhu, Z. Liu, and S. Han, "Deep Leakage from Gradients," 2019.

4. M. Abadi et al., "Deep Learning with Differential Privacy," 2016.

5. A. Yousefpour et al., "Opacus: User-Friendly Differential Privacy Library in PyTorch," 2021.

6. L. Zheng et al., "Sensitivity-Aware Differential Privacy for Federated Medical Imaging," 2025.

7. J. Yang et al., "MedMNIST v2 – A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification," 2023.