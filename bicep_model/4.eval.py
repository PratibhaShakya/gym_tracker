# evaluation.py

import numpy as np
import pandas as pd
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    roc_curve,
    auc
)

# from tensorflow.keras.utils import to_categorical
import warnings
warnings.filterwarnings("ignore")

BASE = r"C:\Users\DELL\Desktop\ML_project\bicep_model"
MODEL_DIR = BASE + r"\model"

# ---------------------------------------
# Load sklearn models and scaler
# ---------------------------------------
print("Loading sklearn models & scaler...")

with open(MODEL_DIR + r"\all_sklearn.pkl", "rb") as f:
    sklearn_models = pickle.load(f)

with open(MODEL_DIR + r"\input_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

print("Loaded OK!\n")


# ---------------------------------------
# Load test.csv
# ---------------------------------------
def describe_dataset(path):
    df = pd.read_csv(path)
    print("\n===== DATASET SUMMARY =====")
    print("Columns:", list(df.columns))
    print("Rows:", df.shape[0])
    print("Columns count:", df.shape[1])
    print(df["label"].value_counts())
    print("Missing values:", df.isnull().values.any())
    print("============================\n")
    return df


test_df = describe_dataset(BASE + r"\test.csv")

# Encode C/L → 0/1
test_df.loc[test_df["label"] == "C", "label"] = 0
test_df.loc[test_df["label"] == "L", "label"] = 1
test_df["label"] = test_df["label"].astype(int)

# Separate X,y
test_x = test_df.drop("label", axis=1)
test_y = test_df["label"]

# Scale using your saved scaler
test_x_scaled = pd.DataFrame(scaler.transform(test_x))


# ---------------------------------------
# Evaluate ALL sklearn models
# ---------------------------------------
print("Evaluating sklearn models...\n")

results = []

for name, model in sklearn_models.items():
    y_pred = model.predict(test_x_scaled)

    p = precision_score(test_y, y_pred, average="macro")
    r = recall_score(test_y, y_pred, average="macro")
    a = accuracy_score(test_y, y_pred)
    f = f1_score(test_y, y_pred, average="macro")
    cm = confusion_matrix(test_y, y_pred, labels=[0, 1])

    results.append((name, p, r, a, f, cm))

df_results = pd.DataFrame(
    results,
    columns=["Model", "Precision", "Recall", "Accuracy", "F1", "Confusion Matrix"]
)

df_results = df_results.sort_values(by="F1", ascending=False).reset_index(drop=True)
print(df_results)

df_results.to_csv(BASE + r"\evaluation.csv", index=False)
print("\nSaved evaluation.csv\n")


# ---------------------------------------
# ROC Curve for BEST MODEL (KNN)
# ---------------------------------------
print("Computing ROC curve for KNN...\n")
best_model = sklearn_models["KNN"]
proba = best_model.predict_proba(test_x_scaled)
positive_probs = proba[:, 1]

fpr, tpr, thresholds = roc_curve(test_y, positive_probs)
roc_auc = auc(fpr, tpr)

# Best threshold
optimal_idx = np.argmax(tpr - fpr)
optimal_threshold = thresholds[optimal_idx]
print("Optimal Threshold:", optimal_threshold)

# Plot ROC
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1], [0,1], 'r--', label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - KNN")
plt.legend()
plt.grid()
plt.show()


# ---------------------------------------
# Confusion Matrix Heatmap (KNN)
# ---------------------------------------
knn_cm = df_results[df_results["Model"] == "KNN"]["Confusion Matrix"].values[0]
cm_df = pd.DataFrame(knn_cm, index=["C", "L"], columns=["C", "L"])

plt.figure(figsize=(6,4))
sns.heatmap(cm_df, annot=True, fmt="g", cmap="Blues")
plt.title("Confusion Matrix - KNN")
plt.show()
