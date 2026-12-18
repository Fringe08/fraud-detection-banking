# Fraud Detection in Banking and Finance

A data mining lab that detects fraudulent financial transactions using supervised and unsupervised machine learning.

## Overview

This project applies machine learning to the PaySim synthetic financial transactions dataset to identify fraud. It compares several classifiers and ends with K-Means clustering to see whether fraud groups naturally.

## Dataset

- **Name:** PaySim (synthetic mobile money transactions)
- **Source:** https://www.kaggle.com/datasets/ealaxi/paysim1
- **File used:** `PS_20174392719_1491204439457_log.csv`
- **Rows used:** first 60,000 (42,000 train / 18,000 test)
- **Target column:** `isFraud` (1 = fraud, 0 = legitimate)
- **Dropped columns:** `type`, `nameOrig`, `nameDest`

The dataset is about 470 MB and is **not included** in this repository. Download it from Kaggle and place it in the project folder.

## Methods

**Preparation:** 70/30 train/test split (`random_state=42`) and standardization with `StandardScaler` (fitted on training data only).

**Supervised models (tuned with GridSearchCV, scoring = ROC AUC, 5-fold CV):**
- Logistic Regression
- Decision Tree
- Naive Bayes
- Support Vector Machine
- Neural Network (MLP)

**Ensemble models (tuned with GridSearchCV):**
- Bagging
- Random Forest
- AdaBoost
- Gradient Boosting
- XGBoost

**Unsupervised learning:** K-Means (2 clusters), with the fraud rate per cluster and the silhouette score.

**Metrics:** accuracy, precision, recall, F1 score and AUC.

## Results

### Supervised and ensemble models (test set)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Logistic Regression | | | | | |
| Decision Tree | | | | | |
| Naive Bayes | | | | | |
| SVM | | | | | |
| Neural Network | | | | | |
| Bagging | 0.9981 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Random Forest | 0.9982 | 1.0000 | 0.0294 | 0.0571 | 0.5147 |
| AdaBoost | 0.9981 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| **Gradient Boosting** | 0.9988 | 0.6970 | 0.6765 | **0.6866** | **0.8380** |
| XGBoost | **0.9989** | 0.9375 | 0.4412 | 0.6000 | 0.7206 |

### K-Means clustering (k = 2)

| Cluster | Fraud rate |
|---|---|
| 0 | 0.2025% |
| 1 | 0.0000% |

Silhouette score: **0.628**

## Discussion

- **Accuracy is misleading.** Only about 0.19% of the test transactions are fraud (about 34 cases), so a model that predicts "not fraud" every time already scores about 99.8% accuracy. Bagging and AdaBoost did exactly that: zero precision, recall and F1, and an AUC of 0.5 (no better than chance).
- **Gradient Boosting performed best overall**, with the highest F1 (0.687) and AUC (0.838), catching about 68% of fraud cases with about 70% precision.
- **XGBoost** had the highest accuracy and very high precision (0.94), but it missed more than half of the fraud cases (recall 0.44).
- **Random Forest** was perfectly precise but found only 1 of the fraud cases (recall 0.03).
- **K-Means:** all fraud fell in cluster 0, and cluster 1 had no fraud. The clusters are well separated (silhouette 0.63), but the fraud rate in cluster 0 is still very low, so unsupervised clustering alone is not enough to detect fraud in this sample.

## Limitations

- Only the first 60,000 rows of the dataset were used, which contain very few fraud cases, so results are sensitive to a handful of examples.
- The data is heavily imbalanced and no resampling (such as SMOTE or class weights) was applied.
- The ensemble hyperparameter grids were reduced to keep run time practical on a laptop.
- Predictions use the default 0.5 threshold; tuning it could improve recall.

## How to run

1. Install Python (Anaconda recommended) and the extra packages:
   ```
   pip install xgboost seaborn
   ```
2. Download the dataset from Kaggle and put the CSV in the same folder as the notebook.
3. Start Jupyter:
   ```
   jupyter notebook
   ```
4. Open the notebook and run the cells from top to bottom.

## Requirements

- Python 3
- pandas, numpy, scikit-learn, matplotlib, seaborn, xgboost
- Jupyter Notebook

## Author

Your name here
