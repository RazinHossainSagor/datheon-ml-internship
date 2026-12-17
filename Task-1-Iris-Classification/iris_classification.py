"""Task 1: Iris Flower Classification"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# 1. Load data
df = pd.read_csv("iris.csv")
print(df.head())
print(df.describe())
print("Missing values:", df.isnull().sum().sum())
print(df["species"].value_counts())

# 2. Visualize
pd.plotting.scatter_matrix(
    df.drop(columns="species"), c=df["species"].astype("category").cat.codes, figsize=(9, 9)
)
plt.savefig("scatter_matrix.png")
plt.close()

# 3. Split
X, y = df.drop(columns="species"), df["species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 4. Compare models with 5-fold cross-validation (training data only)
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC()),
}
scores = {name: cross_val_score(m, X_train, y_train, cv=5).mean() for name, m in models.items()}
for name, score in scores.items():
    print(f"{name}: {score:.3f}")

# 5. Test the best model
best = max(scores, key=scores.get)
model = models[best].fit(X_train, y_train)
pred = model.predict(X_test)
print("\nBest model:", best)
print("Test accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred))
ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.savefig("confusion_matrix.png")
plt.close()

# 6. Predict a new flower
new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)
print("Prediction:", model.predict(new_flower)[0])
