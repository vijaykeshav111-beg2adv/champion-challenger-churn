import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score


# ==============================
# LOAD DATA
# ==============================

path = input("Enter dataset path: ").strip()
target = input("Enter target column: ").strip()

if not os.path.exists(path):
    raise FileNotFoundError("Dataset not found!")

df = pd.read_csv(path).drop_duplicates()

print("\nDataset:", os.path.basename(path))
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ==============================
# PREPARE DATA
# ==============================

if target not in df.columns:
    raise ValueError("Target column not found!")

df = df.dropna(subset=[target])

X = df.drop(columns=[target])
y = df[target]

# Remove ID columns
id_cols = [
    c for c in X.columns
    if c.lower() == "customerid" or c.lower().endswith("id")
]

X = X.drop(columns=id_cols, errors="ignore")

num_cols = X.select_dtypes(
    include="number"
).columns.tolist()

cat_cols = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

print("\nNumeric:", num_cols)
print("Categorical:", cat_cols)


# ==============================
# PREPROCESSING
# ==============================

num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols)
])


# ==============================
# TRAIN / TEST
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining:", len(X_train))
print("Testing:", len(X_test))


# ==============================
# LOGISTIC REGRESSION
# ==============================

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(
        max_iter=2000
    ))
])

params = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__solver": ["liblinear", "lbfgs"]
}


print("\n================================")
print("TRAINING CHAMPION")
print("================================")

grid = GridSearchCV(
    pipeline,
    params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid.fit(X_train, y_train)

model = grid.best_estimator_

pred = model.predict(X_test)


# ==============================
# RESULTS
# ==============================

accuracy = accuracy_score(
    y_test, pred
)

precision = precision_score(
    y_test, pred, zero_division=0
)

recall = recall_score(
    y_test, pred, zero_division=0
)

print("\nBest CV Score:",
      round(grid.best_score_, 4))

print("Best Parameters:",
      grid.best_params_)

print("\nCHAMPION RESULTS")

print("Accuracy:",
      round(accuracy, 4))

print("Precision:",
      round(precision, 4))

print("Recall:",
      round(recall, 4))


# ==============================
# SAVE MODEL
# ==============================

os.makedirs(
    "app/models",
    exist_ok=True
)

bundle = {
    "model": model,
    "feature_columns": X.columns.tolist(),
    "target_column": target,
    "problem_type": "classification",
    "model_name": "Logistic Regression",
    "best_parameters": grid.best_params_,
    "cv_score": grid.best_score_,
    "test_accuracy": accuracy,
    "test_precision": precision,
    "test_recall": recall,
    "dataset_name": os.path.basename(path)
}

joblib.dump(
    bundle,
    "app/models/champion_model.pkl"
)

print(
    "\nChampion saved:"
    "\napp/models/champion_model.pkl"
)