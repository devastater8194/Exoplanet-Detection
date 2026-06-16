# 🌌 Exoplanet Hunting: EDA + Prediction using SMOTE

Detecting exoplanets from stellar flux time-series data using exploratory data analysis, dimensionality reduction, class-imbalance handling, and a comparison of classical ML, deep learning, and gradient boosting models.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
  - [1. Data Preparation](#1-data-preparation)
  - [2. Exploratory Data Analysis](#2-exploratory-data-analysis)
  - [3. Preprocessing](#3-preprocessing)
  - [4. Baseline Models](#4-baseline-models)
  - [5. Dimensionality Reduction](#5-dimensionality-reduction)
  - [6. Logistic Regression & ROC Analysis](#6-logistic-regression--roc-analysis)
  - [7. Handling Class Imbalance with SMOTE](#7-handling-class-imbalance-with-smote)
  - [8. Neural Network Classifiers](#8-neural-network-classifiers)
  - [9. Final Model: XGBoost](#9-final-model-xgboost)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Usage](#usage)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [Acknowledgments](#acknowledgments)

---

## Overview

This project tackles exoplanet detection using the **Kepler labelled time series dataset**, where each row represents a star and its columns represent flux (light intensity) measurements recorded over time. A drop in flux can indicate a planet transiting in front of its star, which is one of the primary methods astronomers use to detect exoplanets.

The core challenge of this dataset is severe **class imbalance**: only ~0.7% of stars in the training set are labelled as having an exoplanet. The notebook walks through this problem end-to-end, from raw data to a tuned final model, documenting what worked and what didn't along the way.

---

## Dataset

### Source

- **Kaggle:** [Kepler Labelled Time Series Data](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data)
- **Link:** https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data
- **Origin:** NASA Kepler Space Telescope

### Description

| Property | Detail |
|---|---|
| Files used | `exoTrain.csv`, `exoTest.csv` |
| Target column | `LABEL` — originally `2` = confirmed exoplanet, `1` = no exoplanet (remapped to `1`/`0`) |
| Features | ~3,000 flux measurements per star (time-series intensity readings) |
| Class balance | ~99.3% non-exoplanet vs ~0.7% exoplanet (training set) |

> **Note:** The raw CSVs are not included in this repo. Download them from the Kaggle link above and place them in an `input/` folder (or update the file paths in the notebook accordingly).

---

## Project Workflow

### 1. Data Preparation
Relabel target classes to a clean `0`/`1` binary format and check for missing values.

### 2. Exploratory Data Analysis
- Class distribution visualization (countplot + pie chart) to surface the imbalance
- Correlation heatmap across flux features
- Time-series flux plots comparing exoplanet vs. non-exoplanet stars, visually identifying periodic dips characteristic of planetary transits

### 3. Preprocessing
Feature scaling applied using `StandardScaler`.

### 4. Baseline Models
Support Vector Classifiers tested with **linear**, **polynomial**, and **sigmoid** kernels — all fail to detect the minority class.

### 5. Dimensionality Reduction
PCA (6 components) applied to the scaled data, followed by an RBF-kernel SVC.

### 6. Logistic Regression & ROC Analysis
- Logistic Regression fit using both `statsmodels` (for coefficient/significance inspection) and `scikit-learn`
- ROC/AUC analysis confirms near-random performance (AUC ≈ 0.50) prior to addressing class imbalance

### 7. Handling Class Imbalance with SMOTE
Synthetic Minority Over-sampling Technique (SMOTE) applied to balance the classes, followed by re-running the RBF SVC.

### 8. Neural Network Classifiers
Two architectures built and compared in TensorFlow/Keras:
- **SELU activations** + L2 regularization + exponential/plateau learning-rate scheduling (SGD optimizer)
- **Swish activations** + He-normal initialization (Adam optimizer)

### 9. Final Model: XGBoost
Trained on SMOTE-oversampled, PCA-transformed data, with `scale_pos_weight` tuned across several values to further correct for residual imbalance.

---

## Results

| Model | Notes | Outcome |
|---|---|---|
| SVC (linear / poly / sigmoid) | Trained on scaled, imbalanced data | 99% accuracy on non-exoplanets, 0% recall on exoplanets |
| PCA + SVC (RBF) | 6 principal components | Same imbalance issue persists |
| Logistic Regression | Statsmodels + sklearn | Poor fit, AUC ≈ 0.50 (random guessing) |
| RBF SVC + SMOTE | Oversampled minority class | First successful exoplanet detections |
| Neural Network (SELU, SGD) | L2 regularization, LR scheduling | Strong on minority class, weaker on majority |
| Neural Network (Swish, Adam) | He-normal init | Reverts to majority-class bias |
| **XGBoost + SMOTE + PCA (final)** | `scale_pos_weight = 0.33` | **Best result** — correctly identifies 2/5 exoplanets in the test set with a **0.64 AUC**, up from the 0.50 baseline |

The final XGBoost model is the strongest performer in this notebook, demonstrating that combining oversampling (SMOTE) with class-weighting can meaningfully improve minority-class detection on this highly imbalanced dataset.

---

## Tech Stack

| Category | Libraries |
|---|---|
| Data handling | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn`, `plotly` |
| Classical ML | `scikit-learn` (SVC, Logistic Regression, PCA, StandardScaler), `statsmodels` |
| Imbalanced data | `imbalanced-learn` (SMOTE) |
| Gradient boosting | `xgboost` |
| Deep learning | `tensorflow`, `keras` |

---

## Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
pip install numpy pandas matplotlib seaborn plotly scikit-learn statsmodels imbalanced-learn xgboost tensorflow
```

### Usage

1. Download `exoTrain.csv` and `exoTest.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data).
2. Place them in a folder matching the path referenced in the notebook (default: `../input/kepler-labelled-time-series-data/`), or update the `pd.read_csv` paths to point to your local copy.
3. Open and run `exoplanet-hunting-eda-smote.ipynb` top to bottom.

---

## Project Structure

```
.
├── exoplanet-hunting-eda-smote.ipynb   # Main analysis notebook
└── README.md
```

---

## Future Improvements

- Experiment with time-series-specific feature extraction (e.g. FFT-based features, wavelet transforms) rather than treating flux as flat tabular features
- Try ensemble stacking of the SMOTE-balanced SVC, neural network, and XGBoost models
- Explore alternative resampling strategies (e.g. ADASYN, SMOTE-Tomek) for comparison against plain SMOTE
- Incorporate cross-validation rather than a single train/test split, given the small number of positive examples

---

## Acknowledgments

Dataset provided by NASA's Kepler Space Telescope mission, hosted on Kaggle by [keplersmachines](https://www.kaggle.com/keplersmachines).
