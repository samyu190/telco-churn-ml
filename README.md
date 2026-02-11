# Telco Customer Churn Prediction

## 🔍 Objective
The objective of this project is to predict whether a telecom customer will churn (Yes/No) using machine learning techniques on the Telco Customer Churn dataset.

---

## 📊 Dataset
Dataset: Telco Customer Churn (Kaggle)

The dataset contains customer information such as:
- Gender
- Senior Citizen
- Tenure
- Monthly Charges
- Contract Type
- Internet Service
- Payment Method
- Churn (Target Variable)

---

## 🧹 Data Preprocessing

The following preprocessing steps were performed:

- Removed `customerID` column (not useful for prediction)
- Converted `TotalCharges` to numeric format
- Removed rows with missing values
- Converted `Churn` column into binary (1 = Yes, 0 = No)
- Applied One-Hot Encoding to categorical variables

---

## 🔀 Train / Validation Split

- 80% Training Data
- 20% Validation Data
- Used Stratified Sampling to maintain class balance

---

## 🤖 Models Used

### 1️⃣ Logistic Regression (Baseline Model)
A linear classification model used as a baseline for comparison.

### 2️⃣ Random Forest (Improved Model)
An ensemble model using multiple decision trees.

---

## 📈 Evaluation Metrics

The following metrics were used:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

## 🏆 Results

After training and evaluation:

- Logistic Regression Accuracy: 80.31%
- Random Forest Accuracy: 79.03%

Logistic Regression performed better than Random Forest in terms of overall accuracy and recall for the churn class.

Logistic Regression achieved better recall for churn customers (0.57), which is important for identifying customers likely to leave.

Therefore, Logistic Regression is selected as the final model.

---

## ▶️ How to Run the Project

1. Install dependencies:
   pip install -r requirements.txt

2. Train the models:
   python train.py

3. Evaluate the models:
   python evaluate.py

