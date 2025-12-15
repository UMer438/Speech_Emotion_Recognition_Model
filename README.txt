# Emotion Detection Week 3 - Neural Network Implementation
Author: Muhammad Umer Yasin (Bitf22m519), Muhammad Aqib (Bitf22m521)
Date: December 6, 2025

## Overview
This folder contains the Week 3 deliverable for the Speech Emotion Recognition assignment. 
We have implemented a Fully Connected Neural Network (FCNN) using TensorFlow/Keras to classify emotions from the speech features extracted in Week 2.

## Files
1. `emotion_detection_week3.ipynb`: The Jupyter Notebook containing the code for:
   - Loading Week 2 data (`features.csv`).
   - Preprocessing (One-Hot Encoding, StandardScaler).
   - FCNN Model Definition (3 Dense Layers, ReLU, Dropout).
   - Training Loop (50 Epochs, Adam Optimizer).
   - Evaluation (Confusion Matrix, Loss Plots, F1-Score).
2. `features.csv`: The dataset file (extracted features).
3. `report.md`: The Week 3 report detailing the methodology, architecture, and results.
4. `README.txt`: This file.

## Requirements
To run the notebook, you need Python with the following libraries:
- tensorflow
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## How to Run
1. Ensure `features.csv` is in the same directory as the notebook.
2. Open `emotion_detection_week3.ipynb` in Jupyter Notebook or Google Colab.
3. Run all cells from top to bottom.
4. The notebook will display the training progress, loss/accuracy plots, and the final classification report.

## Results
The FCNN model achieves approximately 86.8% accuracy on the test set. Detailed analysis is provided in `report.md`.
