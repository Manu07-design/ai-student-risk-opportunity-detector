
# AI Student Risk & Opportunity Detector
# Week 3 – Decision-Making Machine Learning


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)


# 1. Load Dataset

df = pd.read_csv("students.csv")

print("\n Dataset Preview:")
print(df.head())


# 2. Feature Selection

features = ["study_hours", "attendance", "sleep_hours"]
target = "placement_status"

X = df[features]
y = df[target]


# 3. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 4. Logistic Regression Model

log_model = LogisticRegression()
log_model.fit(X_train, y_train)

# Predictions
log_preds = log_model.predict(X_test)
log_probs = log_model.predict_proba(X_test)[:, 1]

print("\n Logistic Regression Evaluation")
print("Confusion Matrix:")
print(confusion_matrix(y_test, log_preds))

print("\nClassification Report:")
print(classification_report(y_test, log_preds))


# 5. Decision Tree (Explainable AI)

tree_model = DecisionTreeClassifier(max_depth=3)
tree_model.fit(X_train, y_train)

print("\n Decision Tree Feature Importance:")
for feature, importance in zip(features, tree_model.feature_importances_):
    print(f"{feature}: {importance:.2f}")


# 6. Risk Scoring System

def risk_level(probability):
    
    if probability < 0.4:
        return "HIGH RISK"
    elif probability < 0.7:
        return "MEDIUM RISK"
    else:
        return "LOW RISK"


# 7. Action Recommendation Engine

def generate_suggestions(study_hours, attendance, sleep_hours):
    suggestions = []

    if study_hours < 6:
        suggestions.append("Increase daily study hours")
    if attendance < 75:
        suggestions.append("Improve class attendance")
    if sleep_hours < 7:
        suggestions.append("Maintain better sleep routine")

    if not suggestions:
        suggestions.append("Keep current performance consistent")

    return suggestions


# 8. Test System on New Student

print("\n Testing on New Student")

# New student input
new_student = {
    "study_hours": 5,
    "attendance": 72,
    "sleep_hours": 6
}

new_X = np.array([
    new_student["study_hours"],
    new_student["attendance"],
    new_student["sleep_hours"]
]).reshape(1, -1)

# Predict probability
placement_probability = log_model.predict_proba(new_X)[0][1]
risk = risk_level(placement_probability)
suggestions = generate_suggestions(
    new_student["study_hours"],
    new_student["attendance"],
    new_student["sleep_hours"]
)

print(f"\n Placement Probability: {placement_probability:.2f}")
print(f" Risk Level: {risk}")
print(" Action Suggestions:")
for s in suggestions:
    print("-", s)


# 9. Final Statement

print("\n AI Student Risk & Opportunity Detector executed successfully.")
