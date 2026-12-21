
import os
import yaml
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. LOAD CONFIGURATION
# --------------------------------------------------

with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

max_depth = params["model"]["max_depth"]
random_state = params["model"]["random_state"]
test_size = params["model"]["test_size"]

print("========== HEATSHIELD ML EXPERIMENT ==========")
print("Max Depth:", max_depth)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

data_path = "data/raw/HeatShield_Ahmedabad_2025.csv"

df = pd.read_csv(data_path)

print("\nDataset shape:", df.shape)


# --------------------------------------------------
# 3. SELECT FEATURES
# --------------------------------------------------

features = [
    "LST_C",
    "NDVI",
    "NDBI",
    "NDWI",
    "Albedo",
    "Built_Fraction",
    "Population",
    "Elevation"
]

X = df[features].copy()

# Handle missing feature values
X = X.fillna(X.median())


# --------------------------------------------------
# 4. GENERATE HEAT RISK SCORE
# --------------------------------------------------

def normalize(column):
    minimum = column.min()
    maximum = column.max()

    if maximum == minimum:
        return column * 0

    return (column - minimum) / (maximum - minimum)


lst_risk = normalize(X["LST_C"])
vegetation_risk = 1 - normalize(X["NDVI"])
ndbi_risk = normalize(X["NDBI"])
built_risk = normalize(X["Built_Fraction"])
moisture_risk = 1 - normalize(X["NDWI"])
population_risk = normalize(X["Population"])


# --------------------------------------------------
# 5. CALCULATE HEAT RISK SCORE
# --------------------------------------------------

df["Heat_Risk_Score"] = (
    0.35 * lst_risk
    + 0.15 * vegetation_risk
    + 0.15 * ndbi_risk
    + 0.15 * built_risk
    + 0.10 * moisture_risk
    + 0.10 * population_risk
) * 100

df["Heat_Risk_Score"] = df["Heat_Risk_Score"].round(2)


# --------------------------------------------------
# 6. GENERATE RISK CATEGORIES
# --------------------------------------------------

def assign_category(score):

    if score <= 25:
        return "LOW"

    elif score <= 50:
        return "MODERATE"

    elif score <= 75:
        return "HIGH"

    else:
        return "EXTREME"


df["Risk_Category"] = df["Heat_Risk_Score"].apply(
    assign_category
)

y = df["Risk_Category"]

print("\nRisk Category Distribution:")
print(y.value_counts())


# --------------------------------------------------
# 7. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=random_state,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 8. CREATE DECISION TREE
# --------------------------------------------------

model = DecisionTreeClassifier(
    max_depth=max_depth,
    random_state=random_state
)


# --------------------------------------------------
# 9. TRAIN MODEL
# --------------------------------------------------

model.fit(X_train, y_train)

print("\nModel trained successfully!")


# --------------------------------------------------
# 10. MAKE PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X_test)


# --------------------------------------------------
# 11. EVALUATE MODEL
# --------------------------------------------------

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test, predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test, predictions,
    average="weighted",
    zero_division=0
)

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))


# --------------------------------------------------
# 12. SAVE TRAINED MODEL
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

model_artifact = {
    "model": model,
    "features": features,
    "classes": model.classes_.tolist(),
    "max_depth": max_depth
}

joblib.dump(model_artifact, "models/model.pkl")

print("\nModel saved successfully at models/model.pkl")
print("\n========== EXPERIMENT COMPLETED ==========")
