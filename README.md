Exoplanet Hunting: EDA + Prediction using SMOTE

Detecting exoplanets from stellar flux time-series data using exploratory data analysis, dimensionality reduction, class-imbalance handling, and a comparison of classical ML, deep learning, and gradient boosting models.

Overview

This project tackles exoplanet detection using the Kepler labelled time series dataset, where each row represents a star and its columns represent flux (light intensity) measurements recorded over time. A drop in flux can indicate a planet transiting in front of its star, which is one of the primary methods astronomers use to detect exoplanets.

The core challenge of this dataset is severe class imbalance: only ~0.7% of stars in the training set are labelled as having an exoplanet. The notebook walks through this problem end-to-end, from raw data to a tuned final model, documenting what worked and what didn't along the way.

Dataset


Source: Kepler Labelled Time Series Data (NASA Kepler Space Telescope)
Link: https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data
Files used: exoTrain.csv, exoTest.csv
Target: LABEL — originally 2 = confirmed exoplanet, 1 = no exoplanet (remapped to 1/0 respectively)
Features: ~3,000 flux measurements per star (time-series intensity readings)
Class balance: ~99.3% non-exoplanet vs ~0.7% exoplanet in the training set



Note: the raw CSVs are not included in this repo. Download them from the Kaggle link above and place them in an input/ (or update the file paths in the notebook accordingly).



Methodology


Data loading & cleaning — relabel target classes, check for missing values.
Exploratory Data Analysis

Class distribution visualization (countplot + pie chart) to surface the imbalance
Correlation heatmap across flux features
Time-series flux plots comparing exoplanet vs. non-exoplanet stars, visually identifying periodic dips characteristic of planetary transits



Preprocessing — feature scaling with StandardScaler
Baseline modeling — Support Vector Classifiers with linear, polynomial, and sigmoid kernels (all fail to detect the minority class)
Dimensionality reduction — PCA (6 components) followed by an RBF-kernel SVC
Logistic Regression — both statsmodels (for coefficient/significance inspection) and scikit-learn implementations
ROC/AUC analysis — confirms near-random performance (AUC ≈ 0.50) prior to addressing class imbalance
Class balancing with SMOTE — synthetic oversampling of the minority class, followed by re-running the RBF SVC
Neural network classifiers — built in TensorFlow/Keras, experimenting with:

SELU activations + L2 regularization + exponential/plateau learning-rate scheduling (SGD optimizer)
Swish activations + He-normal initialization (Adam optimizer)



Final model: XGBoost — trained on SMOTE-oversampled, PCA-transformed data with scale_pos_weight tuning to further correct for residual imbalance


Results

ModelNotesOutcomeSVC (linear / poly / sigmoid)Trained on scaled, imbalanced data99% accuracy on non-exoplanets, 0% recall on exoplanetsPCA + SVC (RBF)6 principal componentsSame imbalance issue persistsLogistic RegressionStatsmodels + sklearnPoor fit, AUC ≈ 0.50 (random guessing)RBF SVC + SMOTEOversampled minority classFirst successful exoplanet detectionsNeural Network (SELU, SGD)L2 regularization, LR schedulingStrong on minority class, weaker on majorityNeural Network (Swish, Adam)He-normal initReverts to majority-class biasXGBoost + SMOTE + PCA (final)scale_pos_weight = 0.33Best result: correctly identifies 2/5 exoplanets in the test set with a 0.64 AUC, up from the 0.50 baseline

The final XGBoost model is the strongest performer in this notebook, demonstrating that combining oversampling (SMOTE) with class-weighting can meaningfully improve minority-class detection on this highly imbalanced dataset.

Tech Stack


Data handling: pandas, numpy
Visualization: matplotlib, seaborn, plotly
Modeling: scikit-learn (SVC, Logistic Regression, PCA, StandardScaler), statsmodels, imbalanced-learn (SMOTE), xgboost, tensorflow / keras


Getting Started

Installation

bashpip install numpy pandas matplotlib seaborn plotly scikit-learn statsmodels imbalanced-learn xgboost tensorflow

Running the notebook


Download exoTrain.csv and exoTest.csv from the Kaggle dataset.
Place them in a folder matching the path referenced in the notebook (default: ../input/kepler-labelled-time-series-data/), or update the pd.read_csv paths to point to your local copy.
Open and run exoplanet-hunting-eda-smote.ipynb top to bottom.


Project Structure

.
├── exoplanet-hunting-eda-smote.ipynb   # Main analysis notebook
└── README.md

Future Improvements


Experiment with time-series-specific feature extraction (e.g. FFT-based features, wavelet transforms) rather than treating flux as flat tabular features
Try ensemble stacking of the SMOTE-balanced SVC, neural network, and XGBoost models
Explore alternative resampling strategies (e.g. ADASYN, SMOTE-Tomek) for comparison against plain SMOTE
Incorporate cross-validation rather than a single train/test split, given the small number of positive examples


Acknowledgments

Dataset provided by NASA's Kepler Space Telescope mission, hosted on Kaggle by keplersmachines.
