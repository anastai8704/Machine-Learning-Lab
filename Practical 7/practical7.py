# -*- coding: utf-8 -*-
"""
Created on Mon Sep 14 13:55:41 2026

@author: Lenovo
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Load dataset
df = pd.read_csv("Banking_dataset.csv")

print("Dataset:")
print(df.head())

# Features and target
X = df.drop("subscribed", axis=1)
y = df["subscribed"].map({"yes": 1, "no": 0})

# Categorical and numerical columns
cat_cols = ["job", "marital", "education", "housing"]
num_cols = ["age", "balance", "duration"]

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])

# ANN model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("ann", MLPClassifier(
        hidden_layer_sizes=(10, 5),
        activation="relu",
        max_iter=1000,
        random_state=42
    ))
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("\nANN Results")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))