# Emotion Detection from Speech using Recurrent Neural Networks (Week 4)

**Deliverable**: Week 4 (RNN, LSTM, GRU)
**Author**: Muhammad Umer Yasin (Bitf22m519), Muhammad Aqib (Bitf22m521)
**Date**: December 22, 2025

---

## 1. Objective
The objective of this week's deliverable is to implement and evaluate **Recurrent Neural Networks (RNNs)** for Speech Emotion Recognition. Unlike the previous approaches (Random Forest, FCNN) which relied on static aggregated features (mean/variance), RNNs are designed to process **time-series data**, allowing them to capture the temporal dynamics and evolution of emotion within a speech utterance. We compare three architectures: Simple RNN, LSTM (Long Short-Term Memory), and GRU (Gated Recurrent Unit).

## 2. Methodology

### 2.1 Sequential Feature Extraction
To leverage the temporal capabilities of RNNs, we modified our feature extraction pipeline:
*   **Feature**: MFCCs (Mel-Frequency Cepstral Coefficients).
*   **Configuration**: 13 Coefficients.
*   **Temporal Preservation**: Instead of averaging over time, we preserved the time steps.
*   **Padding**: Audio files vary in duration. We standardized the input sequence length to **200 frames** (approx. 4.5 seconds) using zero-padding for shorter clips and truncation for longer ones.
*   **Input Shape**: `(Batch_Size, 200, 13)`.

### 2.2 Model Architectures
We implemented four models using TensorFlow/Keras:

1.  **Simple RNN**: One `SimpleRNN` layer (128 units). Prone to vanishing gradient problems.
2.  **LSTM**: One `LSTM` layer (128 units). Uses gating mechanisms.
3.  **GRU**: One `GRU` layer (128 units). Simplified gating compared to LSTM.
4.  **Optimized Bidirectional GRU**: 
    -   Uses `Bidirectional` wrapper to process sequence forwards and backwards.
    -   Added `BatchNormalization` for training stability.

**Common Structure**:
*   Input Layer `(200, 13)`
*   Recurrent Layer `(128 units)` with Dropout (0.3)
*   Dense Layer `(64 units, ReLU)` with Dropout (0.2)
*   Output Layer `(8 units, Softmax)`

## 3. Experiments and Results

### 3.1 Performance Comparison
The models were trained for 20 epochs on the raw sequential data.

| Model | Accuracy | F1-Score | Analysis |
| :--- | :--- | :--- | :--- |
| **Simple RNN** | 14.1% | 0.047 | **Failed**. Cannot learn over 200 time steps due to vanishing gradients. |
| **LSTM** | 47.0% | 0.426 | **Moderate**. Improved over simple RNN but converged slowly. |
| **GRU** | 63.9% | 0.629 | **Good**. Efficient and effective for this dataset size. |
| **Bidirectional GRU** | **72.4%** | **0.718** | **Best**. Bi-directional context and Batch Normalization significantly boosted performance. |

### 3.2 Discussion: Recurrent vs Static Models
Compared to our previous baselines:
*   **Random Forest (Week 2)**: 90.62%
*   **FCNN (Week 3)**: 86.81%
*   **Best RNN (Bi-GRU, Week 4)**: 72.40%

**Analysis**:
The Optimized Bidirectional GRU (72.4%) brought us much closer to the static model performance than the basic RNNs. The remaining gap exists because:
1.  **Feature Complexity**: The static models (Week 2/3) benefited from highly engineered statistical summaries (Mean, Variance, Min, Max). The RNNs had to learn these summaries from scratch from raw noisy sequences.
2.  **Data Volume**: Deep sequence models typically require far more data (10k+ samples) to generalize better than ensemble trees on small datasets (1440 samples).

## 4. Conclusion
While Recurrent Neural Networks are theoretically powerful, this experiment demonstrates that **well-engineered features** often beat **raw deep learning** on small datasets. However, by optimizing with **Bidirectional layers** and **Batch Normalization**, we successfully raised the sequence modeling accuracy to **72.4%**, proving that substantial temporal information can be learned even with limited data.
