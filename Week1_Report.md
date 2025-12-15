# Emotion Detection Week 1: Data Preprocessing

**Deliverable**: Week 1 (Data Exploration & Preprocessing)
**Author**: Muhammad Umer Yasin (Bitf22m519), Muhammad Aqib (Bitf22m521)
**Date**: December 6, 2025

---

## 1. Introduction
The first phase of the Speech Emotion Recognition project focuses on acquiring the dataset, understanding its structure, and preparing it for feature extraction. We selected the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset for our experiments.

## 2. Dataset Overview
RAVDESS is a validated multimodal database of emotional speech and song.

*   **Total Files**: 1440 audio files (Speech only).
*   **Format**: 16-bit PCM WAV.
*   **Sampling Rate**: 48kHz.
*   **Actors**: 24 professional actors (12 female, 12 male).
*   **Emotions**: 8 classes:
    1.  Neutral
    2.  Calm
    3.  Happy
    4.  Sad
    5.  Angry
    6.  Fearful
    7.  Disgust
    8.  Surprised

## 3. Data Loading & Parsing
The core task for Week 1 was to programmatically traverse the dataset columns and extract metadata from the filenames. The RAVDESS filename format is:
`Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav`

Example: `03-01-01-01-01-01-01.wav`
*   `03`: Audio-only
*   `01`: Speech
*   `01`: Neutral (Emotion)
*   `01`: Normal intensity
*   `01`: Statement "Kids are talking by the door"
*   `01`: 1st Repetition
*   `01`: Actor 1

## 4. Preprocessing Steps
1.  **Directory Traversal**: We used Python's `os` and `glob` libraries to recursively find all `.wav` files in the dataset folder.
2.  **Metadata Extraction**: We parsed each filename to extract the 'Emotion' and 'Actor' labels.
3.  **DataFrame Creation**: A Pandas DataFrame was constructed with columns: `['Path', 'Emotion', 'Gender', 'Actor_ID']`.
4.  **Cleaning**: Checked for any corrupted files or missing headers (none found).

## 5. Conclusion
The data is now structured and clean. The resulting DataFrame serves as the foundation for Week 2, where we will extract acoustic features (MFCCs) from these audio paths.
