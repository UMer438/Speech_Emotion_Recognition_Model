# Emotion Detection from Speech using Machine Learning (Week 2)

**Deliverable**: Week 2 (Feature Engineering & Classical ML Models)
**Author**: Muhammad Umer Yasin (Bitf22m519), Muhammad Aqib (Bitf22m521)
**Date**: December 6, 2025

---

## Table of Contents
1. [Abstract](#abstract)
2. [Introduction](#1-introduction)
3. [Methodology](#2-methodology)
    - [2.1 Feature Engineering](#21-feature-engineering)
    - [2.2 Data Preparation](#22-data-preparation)
4. [Experiments and Results](#3-experiments-and-results)
    - [3.1 Model Comparison](#31-model-comparison)
    - [3.2 Best Model Analysis](#32-best-model-analysis)
5. [Conclusion](#4-conclusion)
6. [References](#references)

---

## Abstract
In the second week of the Speech Emotion Recognition project, we focused on extracting meaningful acoustic features from the RAVDESS dataset and establishing a performance baseline using classical Machine Learning algorithms. We extracted a 38-dimensional feature vector (including MFCCs, ZCR, RMS, etc.) for each audio sample. Four classifiers were evaluated: Logistic Regression, SVM, Random Forest, and Gradient Boosting. **Random Forest** emerged as the best performing model with an **accuracy of 90.62%** and an **F1-Score of 0.9056**, demonstrating that ensemble tree-based methods are highly effective for extracting emotional cues from static statistical features.

## 1. Introduction
Following the data acquisition and cleaning in Week 1, the core challenge of Week 2 was to translate raw audio waveforms into a structured numerical format suitable for Machine Learning. Human speech contains various characteristics—pitch, loudness, timbre—that vary with emotion. The goal was to mathematically quantify these characteristics and train classifiers to map them to emotion labels (Angry, Happy, Sad, etc.).

## 2. Methodology

### 2.1 Feature Engineering
We utilized the **Librosa** library to extract several time-domain and frequency-domain features. For each audio file, we computed the **mean** and **variance** of the following:

*   **Zero Crossing Rate (ZCR)**: The rate of sign-changes in the signal (indicative of noisiness/roughness).
*   **Root Mean Square (RMS) Energy**: The loudness or intensity of the speech.
*   **Spectral Centroid**: The "center of mass" of the spectrum (brightness of sound).
*   **Spectral Bandwidth**: The width of the frequency band.
*   **Spectral Rolloff**: The frequency below which a certain percentage of total spectral energy lies.
*   **MFCCs (Mel-Frequency Cepstral Coefficients)**: We extracted 13 coefficients (MFCC 1-13) which represent the short-term power spectrum and are critical for speech recognition.

This resulted in a total of **38 features** per audio sample.

### 2.2 Data Preparation
*   **Dataset**: 1440 audio files from RAVDESS.
*   **Splitting**: 80% Training, 20% Testing (stratified by emotion to ensure balanced classes).
*   **Scaling**: `StandardScaler` was applied for Logistic Regression and SVM models, as they are sensitive to the magnitude of feature values.

## 3. Experiments and Results

We trained and evaluated four different classifiers using the default hyperparameters.

### 3.1 Model Comparison

| Model | Accuracy | F1-Score | Strength/Weakness |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | 55.21% | 0.5442 | Linear model, too simple for complex emotional boundaries. |
| **Support Vector Machine (SVM)** | 77.95% | 0.7779 | Effective in high-dimensional space but slower to train. |
| **Gradient Boosting** | 88.02% | 0.8790 | Strong performance, learns errors sequentially. |
| **Random Forest** | **90.62%** | **0.9056** | **Best Performance.** Robust to overfitting, handles non-linearities well. |

### 3.2 Best Model Analysis
The **Random Forest** classifier achieved the highest accuracy significantly outperforming the linear baseline.
*   **Confusion Matrix Analysis**: The model was exceptionally good at distinguishing high-arousal emotions like **Angry** and **Fearful** (Precision > 0.95).
*   **Challenges**: There was minor confusion between "Calm" and "Neutral" states, which is acoustically reasonable as they share similar low-energy profiles.

## 4. Conclusion
Week 2 demonstrated that **static statistical features** combined with **Ensemble Learning (Random Forest)** provide a very strong baseline (>90%) for Speech Emotion Recognition on the RAVDESS dataset. The high performance suggests that distinct emotions have sufficiently unique spectral signatures (especially in MFCCs) even when aggregated over time.

In Week 3, we will attempt to beat this baseline using Deep Learning (Fully Connected Neural Networks) to see if learnable feature representations can offer further improvements.

## 5. References
1.  McFee, B., et al. (2015). librosa: Audio and Music Signal Analysis in Python.
2.  Scikit-learn: Machine Learning in Python.
