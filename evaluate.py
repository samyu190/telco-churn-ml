import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("Telco-Customer-Churn.csv")

df.drop("customerID", axis=1, inplace=True)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
df = pd.get_dummies(df, drop_first=True)

# -----------------------------
# Split Data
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
# Load Models
# -----------------------------
log_model = joblib.load("logistic_model.pkl")
rf_model = joblib.load("rf_model.pkl")

# -----------------------------
# Predictions
# -----------------------------
log_pred = log_model.predict(X_val)
rf_pred = rf_model.predict(X_val)

print("========== Logistic Regression ==========")
print("Accuracy:", accuracy_score(y_val, log_pred))
print("Confusion Matrix:\n", confusion_matrix(y_val, log_pred))
print("Classification Report:\n", classification_report(y_val, log_pred))

print("\n========== Random Forest ==========")
print("Accuracy:", accuracy_score(y_val, rf_pred))
print("Confusion Matrix:\n", confusion_matrix(y_val, rf_pred))
print("Classification Report:\n", classification_report(y_val, rf_pred))
