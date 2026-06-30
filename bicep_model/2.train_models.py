import pandas as pd
import pickle
import warnings

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

warnings.filterwarnings("ignore")

TRAIN_PATH = "./bicep_model/train.csv"       # your real training dataset
TEST_PATH = "./bicep_model/test.csv"         # your real testing dataset
SCALER_PATH = "./bicep_model/model/input_scaler.pkl"
ALL_MODELS_PATH = "./bicep_model/model/all_sklearn.pkl"
BEST_MODEL_PATH = "./bicep_model/model/KNN_model.pkl"

# -------------------------------------------------------
# DATA LOADING
# -------------------------------------------------------
def load_and_prepare(csv_path):
    df = pd.read_csv(csv_path)

    print("\n===== DATASET =====")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print(df["label"].value_counts())

    # convert C/L to 0/1
    df["label"] = df["label"].map({"C": 0, "L": 1}).astype(int)

    X = df.drop("label", axis=1)
    y = df["label"]
    return X, y


X_train, y_train = load_and_prepare(TRAIN_PATH)
X_test, y_test = load_and_prepare(TEST_PATH)

# -------------------------------------------------------
# SCALE USING TRAIN DATA ONLY
# -------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)

print("\nScaler saved:", SCALER_PATH)

# -------------------------------------------------------
# TRAIN SKLEARN MODELS
# -------------------------------------------------------
algorithms = [
    ("LR", LogisticRegression(max_iter=200)),
    ("SVC", SVC(probability=True)),
    ("KNN", KNeighborsClassifier()),
    ("DTC", DecisionTreeClassifier()),
    ("SGDC", CalibratedClassifierCV(SGDClassifier())),
    ("NB", GaussianNB()),
    ("RF", RandomForestClassifier()),
]

models = {}
results = []

for name, model in algorithms:
    model.fit(X_train_scaled, y_train)
    models[name] = model

    y_pred = model.predict(X_test_scaled)

    acc = round(accuracy_score(y_test, y_pred), 4)
    prec = precision_score(y_test, y_pred, average='binary')
    rec = recall_score(y_test, y_pred, average='binary')
    f1 = f1_score(y_test, y_pred, average='binary')
    cm = confusion_matrix(y_test, y_pred)

    results.append((name, acc, prec, rec, f1, cm))

# Sort by F1 score
results.sort(key=lambda x: x[4], reverse=True)

print("\n===== MODEL RESULTS =====")
for res in results:
    print(f"{res[0]} | Acc: {res[1]} | Prec: {res[2]} | Rec: {res[3]} | F1: {res[4]}")
    print("Confusion Matrix:\n", res[5], "\n")

# Save all sklearn models
with open(ALL_MODELS_PATH, "wb") as f:
    pickle.dump(models, f)

print("All models saved to:", ALL_MODELS_PATH)

# Save best model (KNN or highest F1)
best_model_name = results[0][0]
best_model = models[best_model_name]

with open(BEST_MODEL_PATH, "wb") as f:
    pickle.dump(best_model, f)

print("Best model saved:", BEST_MODEL_PATH)
print("Best model:", best_model_name)
