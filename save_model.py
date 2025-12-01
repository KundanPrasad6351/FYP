import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import pandas as pd
import joblib

DATA_URL = "https://raw.githubusercontent.com/amankharwal/Website-data/master/heart.csv"
OUT_PATH = "models"
OUT_FILE = os.path.join(OUT_PATH, "pipeline_artifact.joblib")

os.makedirs(OUT_PATH, exist_ok=True)

print("Loading data...")
df = pd.read_csv(DATA_URL)

X = df.drop("target", axis=1)
y = df["target"]

categorical_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

artifact = {
    "model": model,
    "scaler": scaler,
    "feature_columns": list(X_encoded.columns),
    "categorical_cols": categorical_cols,
}

joblib.dump(artifact, OUT_FILE)
print(f"Saved artifact to {OUT_FILE}")
