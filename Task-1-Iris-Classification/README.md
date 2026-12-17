# Task 1: Iris Flower Classification

## Objective
Predict the species of an Iris flower (setosa, versicolor, virginica) from its sepal and petal measurements.

## Dataset
150 samples, 4 numeric features, 3 balanced classes, no missing values.

## Method
1. Data inspection and scatter-matrix visualization
2. Stratified 80/20 train-test split
3. 5-fold cross-validation on the training data
4. Final evaluation of the selected model on the test set

## Results
| Model | CV accuracy |
|---|---|
| Logistic Regression | 95.8% |
| KNN | 96.7% |
| SVM | 96.7% |
| Decision Tree | 94.2% |

Selected model: **KNN** (tied with SVM). Test accuracy: **93.3%**.
Setosa was classified perfectly; 2 virginica samples were predicted as versicolor.

![Scatter matrix](scatter_matrix.png)
![Confusion matrix](confusion_matrix.png)

## How to run
```
pip install -r requirements.txt
python iris_classification.py
```
