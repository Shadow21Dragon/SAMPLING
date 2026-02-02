# Sampling Techniques on Imbalanced Credit Card Dataset

## Objective
The objective of this assignment is to study the impact of different sampling techniques on an imbalanced dataset and analyze how these techniques affect the performance of various machine learning models.

## Dataset
The dataset used in this assignment is a highly imbalanced credit card fraud dataset.

Dataset Source:
https://github.com/AnjulaMehto/Sampling_Assignment/blob/main/Creditcard_data.csv

The target variable is `Class`, where:
- 0 → Non-fraudulent transaction
- 1 → Fraudulent transaction

## Data Balancing
The dataset was first converted into a balanced dataset using undersampling of the majority class to ensure equal representation of both classes.

## Sampling Techniques Used
Five sampling techniques were applied:

- Sampling1: Random Oversampling
- Sampling2: Random Undersampling
- Sampling3: SMOTE (Synthetic Minority Oversampling Technique)
- Sampling4: SMOTE + Tomek Links
- Sampling5: No Sampling (Baseline)

## Machine Learning Models Used
Five machine learning models were trained on each sampled dataset:

- M1: Logistic Regression
- M2: Decision Tree Classifier
- M3: Random Forest Classifier
- M4: K-Nearest Neighbors (KNN)
- M5: Naive Bayes Classifier

## Experimental Results

| Model | Sampling1 | Sampling2 | Sampling3 | Sampling4 | Sampling5 |
|------|----------|----------|----------|----------|----------|
| M1 | 0.333 | 0.333 | 0.333 | 0.200 | 0.333 |
| M2 | 0.667 | 0.833 | 0.667 | 0.800 | 0.667 |
| M3 | 0.333 | 0.333 | 0.167 | 0.600 | 0.333 |
| M4 | 0.333 | 0.333 | 0.333 | 0.600 | 0.333 |
| M5 | 0.500 | 0.000 | 0.500 | 0.400 | 0.500 |

## Discussion
The results indicate that sampling techniques significantly influence model performance on imbalanced datasets.
Random Undersampling achieved the highest accuracy of 83.33% with the Decision Tree Classifier.
SMOTE combined with Tomek Links improved the performance of Random Forest and KNN models by reducing noise and class overlap.
Logistic Regression showed minimal sensitivity to sampling methods, while Naive Bayes performed poorly with undersampling.
This study highlights that no single sampling technique is optimal for all models, and the choice of sampling method should be model-specific.

## Conclusion
This assignment demonstrates the importance of selecting appropriate sampling strategies when dealing with imbalanced datasets.
The effectiveness of a sampling technique depends on the learning algorithm and data characteristics.

## How to Run
1. Clone the repository
2. Install required libraries
3. Run the notebook or Python script

## Author
Nitish
