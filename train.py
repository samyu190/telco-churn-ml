import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("Telco-Customer-Churn.csv")

# -----------------------------
# Data Cleaning
# -----------------------------
df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

df = pd.get_dummies(df, drop_first=True)

# -----------------------------
# Split Data (80/20 Stratified)
# -----------------------------
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# Baseline Model
# -----------------------------
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

# -----------------------------
# Improved Model
# -----------------------------
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)
rf_model.fit(X_train, y_train)

# -----------------------------
# Save Models
# -----------------------------
joblib.dump(log_model, "logistic_model.pkl")
joblib.dump(rf_model, "rf_model.pkl")

print("✅ Training complete. Models saved successfully.")
