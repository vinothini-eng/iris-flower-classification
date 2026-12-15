
# DAY 8 - IRIS FLOWER CLASSIFICATION
# KNN, Decision Tree, Random Forest

# Step 1: Import libraries

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Step 2: Load dataset

iris = load_iris()

X = iris.data
y = iris.target

print("Dataset Shape:", X.shape)

print("Features:", iris.feature_names)

print("Target Classes:", iris.target_names)

# Step 3: Convert into DataFrame

df = pd.DataFrame(X, columns=iris.feature_names)

df["Species"] = y

print("\nFirst 5 Rows:")
print(df.head())

# Step 4: Check dataset

print("\nMissing Values:")
print(df.isnull().sum())

print("\nClass Distribution:")
print(df["Species"].value_counts())

# Step 5: Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Step 6: Feature Scaling for KNN

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# Step 7: Create three models

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Step 8: Train and evaluate models

results = []

for name, model in models.items():

    if name == "KNN":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    results.append({
        "Model": name,
        "Accuracy": accuracy
    })

    print("\n------------------------------")
    print("MODEL:", name)
    print("------------------------------")

    print("Accuracy:", accuracy)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    ))

    # Confusion matrix visualization

    plt.figure(figsize=(5, 4))

    sns.heatmap(
        confusion_matrix(y_test, y_pred),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names
    )

    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

# Step 9: Compare model accuracy

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(results_df)

# Step 10: Accuracy visualization

plt.figure(figsize=(8, 5))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.title("Iris Classification Model Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1.05)

plt.show()

# Step 11: Find best model

best_model = results_df.loc[
    results_df["Accuracy"].idxmax()
]

print("\nBest Model:", best_model["Model"])
print("Best Accuracy:", best_model["Accuracy"])
