# Emotion Detection from Speech using Fully Connected Neural Networks (Week 3)

**Deliverable**: Week 3 (Neural Network Implementation)
**Author**: Muhammad Umer Yasin (Bitf22m519), Muhammad Aqib (Bitf22m521)
**Date**: December 6, 2025

---

## Table of Contents
1. [Abstract](#abstract)
2. [Introduction](#1-introduction)
3. [Methodology](#3-methodology)
    - [3.1 Data Preprocessing](#31-data-preprocessing)
    - [3.2 FCNN Architecture](#32-fcnn-architecture)
4. [Experiments and Results](#4-experiments-and-results)
    - [4.1 Experimental Setup](#41-experimental-setup)
    - [4.2 Training History](#42-training-history)
    - [4.3 Evaluation Metrics](#43-evaluation-metrics)
5. [Discussion & Comparison](#5-discussion-comparison)
6. [Conclusion](#6-conclusion)
7. [References](#references)

---

## Abstract
This report builds upon the previous work on Speech Emotion Recognition (SER) by implementing a Fully Connected Neural Network (FCNN). Using the same set of 38 extracted statistical features (MFCCs, ZCR, RMS) from the RAVDESS dataset, we designed and trained a Multi-Layer Perceptron (MLP) with three hidden layers. The FCNN achieved a **Test Accuracy of 86.81%** and a **Weighted F1-Score of 0.8679**. We compare this performance with the Week 2 baseline (Random Forest: 90.62%) and discuss the trade-offs between deep learning and classical ensemble methods for small, structured feature sets.

## 1. Introduction
In Week 2, we established a strong baseline using classical machine learning models, with Random Forest yielding ~90% accuracy. The objective of Week 3 is to explore Deep Learning capabilities by implementing a Fully Connected Neural Network (Deep Neural Network). Neural Networks offer the potential to model more complex, non-linear relationships in the data. This experiment aims to determine if a feed-forward neural architecture can surpass the performance of ensemble trees on the engineered feature set.

## 3. Methodology

### 3.1 Data Preprocessing
The same feature set from Week 2 was utilized:
*   **Features**: 38 scalar values per audio sample (Mean/Variance of MFCCs, ZCR, RMS, etc.).
*   **Scaling**: Unlike tree-based models, Neural Networks are sensitive to feature scales. We applied **StandardScaler** to normalize features (zero mean, unit variance).
*   **Encoding**: Target labels (Emotions) were one-hot encoded for categorical classification.

### 3.2 FCNN Architecture
We implemented a Sequential Keras model with the following structure:
1.  **Input Layer**: 38 neurons (matching feature dimensionality).
2.  **Hidden Layer 1**: 256 neurons, ReLU activation.
    *   *Dropout (0.3)*: To reduce overfitting.
3.  **Hidden Layer 2**: 128 neurons, ReLU activation.
    *   *Dropout (0.3)*: To reduce overfitting.
4.  **Hidden Layer 3**: 64 neurons, ReLU activation.
    *   *Dropout (0.2)*: Fine-grained regularization.
5.  **Output Layer**: 8 neurons, Softmax activation (probabilistic distribution over 8 emotion classes).

**Total Trainable Params**: ~53,000.

## 4. Experiments and Results

### 4.1 Experimental Setup
*   **Framework**: TensorFlow/Keras.
*   **Optimizer**: Adam (Adaptive Moment Estimation).
*   **Loss Function**: Categorical Cross-Entropy.
*   **Batch Size**: 32.
*   **Epochs**: 50 (with Early Stopping patience=10).
*   **Validation Split**: 20% of training data used for monitoring validation loss.

### 4.2 Training History
The model showed rapid convergence.
*   **Training Accuracy** reached >95%.
*   **Validation Accuracy** stabilized around ~86-88%.
*   The loss curves indicated successful learning, with validation loss flattening out, preventing severe overfitting due to the Dropout layers.

### 4.3 Evaluation Metrics
The model was evaluated on the unseen Test Set (20% of data).

| Metric | Value |
| :--- | :--- |
| **Test Accuracy** | **86.81%** |
| **Test Loss** | **0.4876** |
| **Weighted F1-Score** | **0.8679** |

## 5. Discussion & Comparison

We compared the FCNN results with the best performing classical model from Week 2 (Random Forest).

| Model Approach | Accuracy | F1-Score | Key Advantage |
| :--- | :--- | :--- | :--- |
| **Random Forest (Week 2)** | **90.62%** | **0.9056** | Robust to small data, handles non-linearities well without scaling. |
| **FCNN (Week 3)** | 86.81% | 0.8679 | Learnable weights, potential for fine-tuning. |

**Analysis**:
The FCNN performed admirably (86.8%) but slightly underperformed the Random Forest (90.6%).
*   **Data Size**: Neural Networks typically thrive on large datasets. With only ~1440 samples, the network may struggle to generalize better than an ensemble of trees which is highly effective for tabular/structured data.
*   **Feature Nature**: We are using *hand-crafted static features* (means/variances). If we were using raw spectrograms with CNNs (Week 4 plan), Deep Learning would likely outperform classical methods by learning spatial/temporal patterns that static features miss.
*   **Overfitting**: Despite Dropout, the gap between Train (>95%) and Test (86%) suggests some overfitting, common in NN training on small data.

## 6. Conclusion
We successfully implemented and trained a Deep Neural Network for emotion recognition. While it did not surpass the strong Random Forest baseline, it achieved a competitive 86.81% accuracy, proving that the network can effectively learn the emotional mappings from the provided features. Future work in Week 4 involving CNNs and LSTMs on raw data is expected to unlock the true potential of Deep Learning for this task.

## 7. References
1.  TensorFlow Documentation: https://www.tensorflow.org/
2.  Livingstone, S. R., & Russo, F. A. (2018). RAVDESS. *PLoS ONE*.
