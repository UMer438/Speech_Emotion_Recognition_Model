# Speech Emotion Recognition System

**Authors:** Muhammad Umer Yasin (Bitf22m519), Muhammad Aqib (Bitf22m521)  
**Dataset:** RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)

---

## 📌 Project Overview
This project builds a comprehensive comparative pipeline to classify human emotions from speech audio. Over the course of four weeks, we implemented and evaluated three distinct paradigms of classification:
1.  **Classical Machine Learning** (Feature Engineering + Random Forest)
2.  **Deep Feed-Forward Networks** (FCNN/MLP on static features)
3.  **Deep Sequence Modeling** (RNN, LSTM, GRU on time-series Data)

The system analyzes audio files to detect 8 different emotions:
`Neutral`, `Calm`, `Happy`, `Sad`, `Angry`, `Fearful`, `Disgust`, `Surprised`.

---

## 📂 Deliverables & Results

### 📄 [Final Consolidated Report (Deliverable 5)](Deliverable-5_Report.md)
This is the complete technical documentation of the project, including Introduction, Methodology, Experiments, and Conclusion. **Start here for a full understanding.**

### 🔹 Week 1: Data Preprocessing
-   **File:** `emotion_detection_week1.ipynb`
-   **Objective:** Data acquisition, metadata parsing, and exploratory data analysis.

### 🔹 Week 2: Classical ML Baseline
-   **File:** `emotion_detection_week2.ipynb`
-   **Method:** extracted 38 statistical features (MFCCs, ZCR, RMS) and trained Random Forest.
-   **Result:** **90.62% Accuracy** (Best Performer).

### 🔹 Week 3: Fully Connected Neural Network
-   **File:** `emotion_detection_week3.ipynb`
-   **Method:** 3-layer Deep MLP trained on static features with Dropout.
-   **Result:** 86.81% Accuracy.

### 🔹 Week 4: Recurrent Neural Networks (RNNs)
-   **File:** `emotion_detection_week4.ipynb`
-   **Method:** Trained Simple RNN, LSTM, and **Bidirectional GRU** on raw sequential MFCC data (T=200).
-   **Result:** 72.40% Accuracy (Bi-GRU).

---

## 📊 Performance Comparison

| Approach | Model | Accuracy | F1-Score |
| :--- | :--- | :--- | :--- |
| **Classical ML** | **Random Forest** | **90.62%** 🏆 | **0.91** |
| **Deep Learning (Static)** | FCNN (MLP) | 86.81% | 0.87 |
| **Deep Learning (Seq)** | Bidirectional GRU | 72.40% | 0.72 |
| | Standard LSTM | 47.00% | 0.43 |

![Model Comparison](model_comparison.png)

---

## 🚀 How to Run

### Prerequisites
```bash
pip install numpy pandas matplotlib seaborn librosa scikit-learn tensorflow
```

### Execution Order
1.  **Extract Features**: Run `emotion_detection_week2.ipynb` to generate `features.csv`.
2.  **Train Models**:
    -   Run `emotion_detection_week2.ipynb` for Random Forest.
    -   Run `emotion_detection_week3.ipynb` for FCNN.
    -   Run `emotion_detection_week4.ipynb` for RNN/LSTM/GRU models.
