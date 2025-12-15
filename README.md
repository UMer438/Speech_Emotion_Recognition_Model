# Speech Emotion Recognition System

**Authors:** Muhammad Umer Yasin (Bitf22m519), Muhammad Aqib (Bitf22m521)
**Dataset:** RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)

---

## 📌 Project Overview
This project builds a Machine Learning and Deep Learning pipeline to classify human emotions from speech audio. Over the course of three weeks, we progressed from raw data processing to classical ML classifiers, and finally to Deep Neural Networks.

The system analyzes audio files to detect 8 different emotions:
`Neutral`, `Calm`, `Happy`, `Sad`, `Angry`, `Fearful`, `Disgust`, `Surprised`.

## 📂 Project Structure & Deliverables

The project is organized into weekly deliverables, each building upon the last.

### 🔹 Week 1: Data Preprocessing
**File:** `emotion_detection_week1.ipynb`
-   **Objective:** Data acquisition and exploratory data analysis.
-   **Tasks:**
    -   Parsing RAVDESS filenames to extract labels (Actor, Emotion, Intensity).
    -   Audio signal visualization (Waveforms, Spectrograms).
    -   Data cleaning and metadata dataframe creation.

### 🔹 Week 2: Feature Engineering & ML Baseline
**File:** `emotion_detection_week2.ipynb`
-   **Objective:** Establishing a baseline using classical ML.
-   **Method:**
    -   Extracted **38 Acoustic Features** using `Librosa`: MFCCs (Mean/Var), Zero Crossing Rate, RMS Energy, Spectral Centroid, Bandwidth, Rolloff.
    -   Trained 4 Models: Logistic Regression, SVM, Gradient Boosting, and Random Forest.
-   **Result:** **Random Forest** achieved the best accuracy of **90.62%**.

### 🔹 Week 3: Deep Learning (FCNN)
**File:** `emotion_detection_week3.ipynb`
-   **Objective:** Implementing a Deep Neural Network.
-   **Method:**
    -   Designed a **Fully Connected Neural Network (FCNN/MLP)** using TensorFlow/Keras.
    -   Architecture: 3 Hidden Layers (256, 128, 64 units) with ReLU and Dropout (0.3).
    -   Standard Scaling applied to features for stable training.
-   **Result:** The Deep Learning model achieved a **Test Accuracy of 86.81%**.

---

## 🚀 How to Run

### Prerequisites
Install the required Python libraries:
```bash
pip install numpy pandas matplotlib seaborn librosa scikit-learn tensorflow
```

### Dataset
Ensure the RAVDESS dataset is unzipped in the `./archive` directory.
Structure: `./archive/Actor_01/*.wav`, etc.

### Execution
1.  **Extract Features**: Run `emotion_detection_week2.ipynb` first. This will process the audio files and generate `features.csv`.
2.  **Train Models**:
    -   Run the rest of **Week 2 Notebook** to see Random Forest results.
    -   Run **Week 3 Notebook** to train the Neural Network. It loads the `features.csv` generated in the previous step.

---

## 📊 Results Summary

| Approach | Model | Accuracy |
| :--- | :--- | :--- |
| **Classical ML (Week 2)** | Logistic Regression | 55.2% |
| | SVM | 77.9% |
| | **Random Forest** | **90.6%** 🏆 |
| **Deep Learning (Week 3)** | Fully Connected NN (MLP) | 86.8% |

*Note: While Random Forest slightly outperformed the simple FCNN on this structured feature set, Neural Networks offer greater potential for scaling with larger datasets or raw audio inputs (CNN/LSTM).*

---

## 📄 Documentation
Detailed reports for each week are available:
-   [Week 1 Report](Week1_Report.md)
-   [Week 2 Report](Week2_Report.md)
-   [Week 3 Report](Week3_Report.md)
