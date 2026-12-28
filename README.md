# Sensitivity-Aware Adaptive Privacy-Preserving Federated Learning for Smart Healthcare Systems

## 1. Project Overview

Federated learning allows healthcare institutions to train a shared model without sending raw patient images to a central server. However, shared model updates can still reveal information about local training data.

This project proposes a client-specific privacy budget based on each healthcare institution’s sensitivity score. The goal is to balance privacy protection, classification performance, and communication cost.

The preliminary experiments use PneumoniaMNIST chest X-rays across five simulated healthcare clients. Adaptive differential privacy and Top-k sparsification are proposed components that have not yet been implemented or evaluated.

## 2. Project Objectives

- Classify chest X-rays as normal or pneumonia using federated learning.
- Keep medical images at their local clients.
- Assign each client a sensitivity score and a corresponding privacy budget.
- Use differentially private stochastic gradient descent (DP-SGD) to clip gradients and add calibrated noise.
- Reduce communication cost through Top-k sparsification.
- Evaluate classification performance using accuracy, macro F1-score, and a confusion matrix.

## 3. System Architecture

The central server sends the global model to five healthcare clients. Each client trains a local CNN on its own images. In the proposed workflow, the client applies its privacy budget and sparsifies the protected update before sending it to the server. The server combines the updates using weighted federated averaging.

<p align="center">
  <img src="img/Figure_1_Proposed_Architecture.png" width="100%" alt="Proposed federated learning architecture">
  <br>
  <em>Figure 1. Proposed sensitivity-aware adaptive privacy-preserving federated learning architecture.</em>
</p>

## 4. Dataset Description

The project uses PneumoniaMNIST from MedMNIST v2. The dataset contains 5,856 chest X-rays in two classes: normal and pneumonia.

<p align="center">
  <img src="img/Figure_2_Dataset_Samples.png" width="85%" alt="Sample normal and pneumonia chest X-rays">
  <br>
  <em>Figure 2. Sample normal and pneumonia chest X-rays.</em>
</p>

| Dataset split | Images |
|---|---:|
| Training | 4,708 |
| Validation | 524 |
| Test | 624 |

The experiments use 224 × 224 grayscale images. The test set was not used in the preliminary results.

The training images were divided among five clients using a Dirichlet distribution with α = 0.5. Each image was assigned to exactly one client.

<p align="center">
  <img src="img/Figure_3_Client_Distribution.png" width="85%" alt="Class distribution across five healthcare clients">
  <br>
  <em>Figure 3. Non-IID distribution of normal and pneumonia images across five clients.</em>
</p>

## 5. Proposed Methodology

Each client receives a sensitivity score between 0 and 1. The system administrator sets the score according to the applicable privacy policy.

The proposed privacy budget for client \(k\) is:

```math
\epsilon_k = \epsilon_{\max} - s_k(\epsilon_{\max} - \epsilon_{\min})
```

A higher sensitivity score gives the client a smaller privacy budget. Under the same differential privacy definition and accounting method, a smaller budget provides stronger privacy protection.

The proposed training process is:

1. Train the local CNN on the client’s medical images.
2. Clip per-example gradients and add calibrated noise using DP-SGD.
3. Track cumulative privacy loss across training rounds.
4. Retain the k largest-magnitude components of the protected update.
5. Send the sparse update to the server for weighted averaging.

The preliminary experiments do not include DP-SGD, privacy accounting, or Top-k sparsification.

## 6. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Implementation |
| PyTorch | CNN training and federated learning |
| Google Colab | Experiment environment |
| MedMNIST | Medical image dataset |
| Opacus | Proposed DP-SGD integration |
| Git and GitHub | Version control |

## 7. Experimental Results

### Federated Training Performance

The client-weighted Poisson-sampling experiment ran for five federated rounds. Validation accuracy decreased from 71.37% to 65.27%, while macro F1 increased from 50.13% to 60.62%.

<p align="center">
  <img src="img/Figure_4_Training_Performance.png" width="85%" alt="Validation accuracy and macro F1 across five rounds">
  <br>
  <em>Figure 4. Validation accuracy and macro F1 across five federated rounds.</em>
</p>

### Confusion Matrix

In the final round, the model correctly classified 81 normal images and 261 pneumonia images. It misclassified 54 normal images as pneumonia and 128 pneumonia images as normal.

<p align="center">
  <img src="img/Figure_5_Confusion_Matrix.png" width="70%" alt="Validation confusion matrix">
  <br>
  <em>Figure 5. Validation confusion matrix for client-weighted Poisson sampling.</em>
</p>

### Model Comparison

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Majority-class predictor | 74.24% | 42.61% |
| Standard FedAvg | 74.24% | 42.61% |
| Class-balanced FedAvg | 65.65% | 62.21% |
| Poisson-sampled FedAvg | 70.04% | 47.58% |
| Client-weighted Poisson FedAvg | 65.27% | 60.62% |
| Centralized diagnostic | 72.71% | 63.89% |

<p align="center">
  <img src="img/Figure_6_Model_Comparison.png" width="90%" alt="Preliminary validation performance comparison">
  <br>
  <em>Figure 6. Preliminary validation performance across training configurations.</em>
</p>

The runs used different training settings, so the results do not establish that one method is better than another. Standard FedAvg matched the majority-class predictor. Class-balanced FedAvg had a higher macro F1, showing why accuracy alone can be misleading on this imbalanced dataset.

## 8. Limitations and Future Work

The five clients are simulated partitions of one benchmark dataset, not separate hospitals. The results use validation data only. The experiments do not yet provide a differential privacy guarantee.

Next steps are to implement adaptive privacy budgets, DP-SGD, cumulative privacy accounting, and Top-k sparsification. Controlled experiments should then compare non-private, fixed-budget, and sensitivity-aware training on privacy loss, classification performance, and communication cost.

## 9. Team Members

Saveetha Engineering College, Chennai, India

| Name | Department |
|---|---|
| Kolli Amos Daniel | Artificial Intelligence and Machine Learning |
| D. Bala Subramanyam | Computer Science and Engineering |
| K. Hemanth Yadav | Cyber Security |
| M. V. Vamsidhar Reddy | Computer Science and Engineering |

## 10. References

1. B. McMahan et al., “Communication-Efficient Learning of Deep Networks from Decentralized Data,” 2017.
2. L. Zhu, Z. Liu, and S. Han, “Deep Leakage from Gradients,” 2019.
3. M. Abadi et al., “Deep Learning with Differential Privacy,” 2016.
4. A. Yousefpour et al., “Opacus: User-Friendly Differential Privacy Library in PyTorch,” 2021.
5. J. Yang et al., “MedMNIST v2: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification,” 2023.