# Speech Emotion Recognition Systems: A Comparative Analysis of Machine Learning and Deep Learning Models

**Muhammad Umer Yasin\*** and **Muhammad Aqib\&#8224;**  
Department of Information Technology, Punjab University College of Information Technology  
Lahore, Pakistan  
\*BITF22M519@pucit.edu.pk, \&#8224;BITF22M521@pucit.edu.pk

---

## Abstract
The rapid advancement of Human-Computer Interaction (HCI) necessitates systems that can perceive not just the semantic content of speech, but also the affective state of the speaker. This project presents a detailed study of Speech Emotion Recognition (SER) using the validated Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). We implemented and evaluated a diverse range of computational approaches, evolving from traditional Machine Learning classifiers to advanced Deep Learning architectures. Our methodology encompasses three distinct phases of experimentation: (1) Feature Engineering with Classical Classifiers (Random Forest, SVM) using high-dimensional statistical vectors derived from MFCCs; (2) Deep Feed-Forward modeling using a Multi-Layer Perceptron (MLP) to capture non-linear feature interactions; and (3) Temporal Sequence Modeling using Recurrent Neural Networks (RNNs) and Gated Recurrent Units (GRUs) to learn from raw time-series data. Experimental results on a stratified 80-20 split indicate that for this limited dataset (N=1440), the Random Forest classifier yielded the highest observed accuracy of 90.62%, successfully distinguishing complex emotional states. In contrast, deep sequence models struggled to generalize, with the best Recurrent model (Bidirectional GRU) achieving 72.40%. This report provides a comprehensive analysis of these results, specifically highlighting the challenge of data scarcity in training deep architectures and the limitation of actor-overlap in standard splitting strategies.

**Keywords**: Speech Emotion Recognition, Affective Computing, Random Forest, Deep Learning, LSTM, GRU, MFCC, Transformers.

## 1. Introduction
Affective Computing aims to bridge the gap between human emotional expression and digital response, a capability essential for the next generation of empathetic Artificial Intelligence. Within this domain, Speech Emotion Recognition (SER) focuses on identifying the emotional state of a speaker from the acoustic properties of their voice, independent of linguistic content. This technology is increasingly critical for real-world applications ranging from automated call center monitoring and interactive voice response (IVR) systems to mental health assessment tools that detect signs of depression or anxiety through vocal patterns.

The primary challenge in SER lies in the effective modeling of audio signals, which are high-dimensional, highly temporal, and subject to significant variability across different speakers and recording environments. Humans naturally perceive emotion through subtle variations in pitch (prosody), loudness (energy), and timbre (spectral qualities). Replicating this perception computationally requires robust feature extraction and sophisticated pattern recognition. Key objectives of this project were:

*   To curate and preprocess the RAVDESS dataset, a high-quality actor-based corpus, ensuring it is suitable for computational modeling.
*   To extract robust paralinguistic features, specifically Mel-Frequency Cepstral Coefficients (MFCCs), which mimic the logarithmic perception of human hearing.
*   To rigorously compare the efficacy of Classical Machine Learning (Random Forest) versus Deep Learning (MLP, RNN, GRU) architectures on a limited-size dataset, identifying the trade-offs between model complexity and data availability in low-resource scenarios.

## 2. Related Work
The evolution of Speech Emotion Recognition has progressed through three distinct eras, each characterized by different mathematical paradigms:

### Statistical Modeling
Early research in the field relied heavily on Hidden Markov Models (HMMs) and Gaussian Mixture Models (GMMs). These generative models attempted to capture the stochastic properties of speech segments and the probability distributions of transitions between states. while effective for simple tasks, they often struggled to discriminate between complex, nuanced emotions due to their rigid statistical assumptions.

### Global Feature Engineering
A significant shift occurred with the introduction of "computational paralinguistics," where the focus moved to extracting large, static feature vectors that summarize an entire utterance. This approach, often utilized in competitions like the INTERSPEECH ComParE challenges, involves calculating hundreds of functionals (mean, max, variance, range) over low-level descriptors. Classifiers like Support Vector Machines (SVMs) and Random Forests became the standard, proving highly effective for datasets where the number of samples is in the thousands rather than millions.

### Deep Learning Approaches
The most recent era is dominated by Deep Learning. Convolutional Neural Networks (CNNs) have been applied to spectrogram images to learn spatial features of sound, while Recurrent Neural Networks (LSTMs/GRUs) are used to model the long-term temporal dependencies of speech. Most recently, Self-Supervised Learning (SSL) models and Transformers have set new benchmarks by pre-training on massive unlabeled corpora, allowing them to learn rich general-purpose audio representations that can be fine-tuned for emotion tasks.

## 3. Methodology

Our research methodology was designed to incrementally increase complexity, allowing us to isolate the effects of feature engineering versus representation learning.

### 3.1 Phase 1: Feature Engineering and Traditional ML
To establish a strong baseline, we focused on "Global Feature Statistics," reducing variable-length audio into fixed-length vectors. This approach assumes that emotion is a "global" property of the utterance.

*   **Feature Extraction**: Using the `librosa` library, we extracted low-level descriptors (LLDs) for each audio frame:
    *   *MFCCs (1-13)*: Spectral envelope features that represent the "timbre" of the voice.
    *   *Zero Crossing Rate (ZCR)*: A measure of signal noisiness, useful for distinguishing voiceless sounds.
    *   *RMSE*: The Root Mean Square Energy, representing the loudness or intensity of the speech.
    *   *Spectral Centroid/Rolloff*: Measures of the "brightness" of the sound spectrum.
    
    For each LLD, we computed the **mean** and **variance** across the entire clip. This aggregation results in a cohesive statistical vector of length 38, effectively summarizing the dynamic signal into a static fingerprint.

*   **Classifiers**: We assessed Random Forest (100 trees), Gradient Boosting, SVM (RBF kernel), and Logistic Regression. Hyperparameters were selected empirically based on preliminary experiments to balance bias and variance.

### 3.2 Phase 2: Fully Connected Neural Network
We explored whether a non-linear deep classifier could map the static features better than decision trees.

*   **Architecture**: We designed a deep Multi-Layer Perceptron (MLP) with three dense hidden layers. The network structure was Input (38) $\rightarrow$ Dense(256) $\rightarrow$ Dense(128) $\rightarrow$ Dense(64) $\rightarrow$ Output(8). The ReLU activation function was used to introduce non-linearity.
*   **Regularization**: Dropout layers with a rate of 0.3 were heavily applied after each dense layer. This technique randomly deactivates neurons during training, forcing the network to learn redundant representations and mitigating the risk of overfitting given the high parameter-to-data ratio.

### 3.3 Phase 3: Deep Sequence Modeling (RNNs)
Addressing the potential loss of temporal information in Phase 1 (where time is averaged out), we utilized the raw sequence data to let the model learn the time-dependent evolution of emotion.

*   **Input**: The input was a sequence of $(T \times 13)$ MFCC frames. A fixed length of $T=200$ frames (~4 seconds) was chosen to cover the full duration of most utterances in RAVDESS, ensuring consistent tensor shapes for batch processing.
*   **Models**:
    *   *Simple RNN*: 128 units (Baseline). Captures immediate history but suffers from short memory.
    *   *LSTM*: Long Short-Term Memory units, which use a cell state and three gates (input, forget, output) to retain information over long sequences.
    *   *Bi-Directional GRU*: Gated Recurrent Units processed bi-directionally. This allows the network to access context from both the past (preceding speech) and the future (succeeding speech) at any point in the sequence, offering the richest temporal context.

## 4. Experiments and Results

### 4.1 Dataset and Setup
*   **Dataset**: We utilized the RAVDESS (Speech-only subset), consisting of 1440 audio files recorded by 24 professional actors (12 male, 12 female) expressing 8 discrete emotions.
*   **Splitting**: The data was split into 80% Training and 20% Testing sets using stratified sampling to ensure equal distribution of emotion classes.
*   **Metrics**: We report Accuracy and F1-Score to account for class balance.

### 4.2 Results Analysis
The table below and Figure 1 present the comparative performance of all models.

**Table 1: Model Performance Comparison on Test Set**

| Type | Model | Accuracy | F1-Score |
| :--- | :--- | :--- | :--- |
| **Feature Eng.** | Logistic Regression | 55.21% | 0.54 |
| | **Random Forest** | **90.62%** | **0.91** |
| **Deep Static** | FCNN (MLP) | 86.81% | 0.87 |
| **Deep Seq.** | Simple RNN | 14.10% | 0.05 |
| | LSTM | 47.00% | 0.43 |
| | **Bi-Directional GRU** | **72.40%** | **0.72** |

![Comparative Test Accuracy](model_comparison.png)  
*Figure 1: Comparative Test Accuracy across all implemented architectures. Note: Error bars are not shown as results reflect a single train-test split.*

Under the speaker-dependent 80-20 split, the **Random Forest** achieved the highest observed accuracy. The ensemble of decision trees proved exceptionally robust in this setup, efficiently handling the non-linear decision boundaries of the statistical features without the need for extensive data scaling or massive datasets.

### 4.3 Discussion on Deep Learning Performance
The Sequence Models (RNNs) yielded significantly lower performance compared to the static baselines. The Simple RNN's failure (14.1\%) is largely attributed to the vanishing gradient problem, where gradients become too small to effectively update weights over a sequence length of $T=200$. While the Bi-Directional GRU improved performance drastically to 72.4\%, it still did not match the static baseline. This result highlights a fundamental constraint: N\"aively trained deep architectures without data augmentation, regularization, or pre-training often struggle to generalize under limited data regimes (N=1152 training samples). The gap between training and validation performance observed during experiments suggests that the high-capacity models overfitted to the training set noise rather than learning generalizable temporal emotion patterns.

## 5. Limitations of Study
It is crucial to acknowledge specific methodological limitations in this work to contextualize our findings:

1.  **Data Leakage Risk**: The dataset was split using a stratified random sampling strategy. Since RAVDESS contains multiple utterances per actor, it is highly probable that the same actors appeared in both the training and testing distributions. This "speaker-dependent" evaluation likely inflated the reported accuracy of the Random Forest model, as the model may have learned to recognize actor identities rather than universal, speaker-independent emotion cues. A Leave-One-Speaker-Out (LOSO) evaluation would be the gold standard for rigor.
2.  **Evaluation Constraints**: Results are reported on a single arbitrary train-test split without Cross-Validation. Furthermore, lack of per-class confusion matrices limits our ability to analyze specific emotion confusions (e.g., distinguishing between Happy and Angry).
3.  **Hyperparameter Optimization**: Due to computational constraints, extensive grid search was not performed; parameters were developed based on heuristic tuning.

## 6. Conclusion
This study benchmarks Speech Emotion Recognition approaches on the RAVDESS dataset. We demonstrate that for this specific experimental setup, a **Random Forest** classifier utilizing carefully engineered statistical features achieved the highest accuracy (90.62%). This suggests that in data-constrained environments, feature engineering remains a powerful competitor to end-to-end deep learning. However, we interpret these results with caution due to the potential for actor-identity leakage. Future work should prioritize speaker-independent validation protocols and consider Transfer Learning (e.g., Wav2Vec 2.0) to overcome the data scarcity issues inherent in training deep sequence models.
